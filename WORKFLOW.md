# Workflow: TerraMind embeddings for daily forest GPP

Predict daily gross primary productivity (GPP) at four ICOS forest sites in Sweden
(SE-Htm, SE-Nor, SE-Ros, SE-Svb) from weather and frozen or fine-tuned TerraMind embeddings
of Sentinel-2 and Sentinel-1, evaluated leave-one-site-out.

The methodology diagram is in the [README](README.md#methodology).

## Run everything

```bash
conda env create -f environment.yml        # once
conda activate terramind-gpp
python scripts/check_terramind_env.py      # TerraMind loads and runs

bash run_pipeline.sh                       # all steps
bash run_pipeline.sh experiments report    # only the modelling part
```

## Settings

Everything a user changes is in `config.yaml`; the scripts take their defaults from it.

| Section | Controls |
|---|---|
| `sites` | tower names and coordinates (names must match the flux table and `<site>_BAxHeight.tif`) |
| `study` | years and months searched for images |
| `paths` | flux table, structure rasters, pair dates, embeddings, results, report |
| `imagery` | cloud thresholds, chip clear fraction, S1 window around the S2 date |
| `model` | TerraMind backbone |
| `finetune` | trained blocks, epochs, learning rates |
| `experiments` | daily/hourly target, pairing gap, cross-validation, embedding windows, PCA, seeds |
| `report` | embedding window shown in the final tables and figures |

`python -m gpp.config check` validates the file and lists which inputs exist. A second setup can live in its own
file: `GPP_CONFIG=my_config.yaml bash run_pipeline.sh`. Command-line options of each script still override the file.

See [data/README.md](data/README.md) for input formats and for linking the shared data on the JupyterHub.
The `pairs` and `embed` steps download from the Copernicus Data Space (openEO); they ask for a
CDSE login in the browser.

## Steps

| # | Step | Script | Output |
|---|---|---|---|
| 1 | `pairs` | `check_s2_s1_pairs.py` | `data/pairs/s2_s1_pairs.csv`: S2 dates (May–July 2017–2019) with an S1 acquisition within ± 3 days |
| 2 | `embed` | `embed_pairs.py` | `emb_archive_pairs/`: S2 L2A + S1 GRD chips (224 × 224 px, 10 m, centred on the tower, ≥ 85 % cloud-free), frozen TerraMind v1-tiny tokens (14 × 14 × 192) |
| 3 | `modality` | `embed_modality.py` | `emb_archive_s2only/`, `emb_archive_s1only/`: same dates and chips, one modality |
| 4 | `finetune` | `finetune_terramind.py` | `emb_archive_pairs_ft/`: TerraMind with the last 2 blocks fine-tuned to regress a LiDAR target per 160 m token (default BA×H), then re-embedded |
| 5 | `experiments` | `run_experiments.py` | `outputs/runs/<arm>/seed<n>/`: daily GPP, flux day paired with the nearest image within ± 5 days, XGBoost on weather ± 8 PCA components of the 640 m embedding window, leave-one-site-out |
| 6 | `report` | `modality_report.py` | `outputs/report/`: NRMSE tables (`tables.md`) and figures |

Shared code lives in the `gpp/` package and is imported by every script:

| Module | Content |
|---|---|
| `gpp/config.py` | loads and validates `config.yaml`; fixed constants (bands, chip geometry, predictors) |
| `gpp/chips.py` | chip grid around a tower, reading openEO downloads onto it, S2/S1 input selection |
| `gpp/terramind.py` | input standardisation, TerraMind encoder, frozen embedding |
| `gpp/structure.py` | fine-tuning target (BA×H, biomass, …) on the 160 m token grid |
| `gpp/utils.py` | logging, embedding window |

Fine-tuning on another target raster, e.g. above-ground biomass in Mg/ha:

```bash
python scripts/finetune_terramind.py --target-dir data/AGB --target-pattern "{site}_500x500.tif" \
    --target-agg mean --out data/embeddings/emb_archive_pairs_ft_agb
python scripts/run_experiments.py --archive data/embeddings/emb_archive_pairs_ft_agb --out outputs/runs/pairs_ft_agb/seed42
python scripts/modality_report.py ... --ft <BA×H runs> --ft-label "Fine-tuned on BA×H" \
    --ft2 outputs/runs/pairs_ft_agb/seed42/experiments_* --ft2-label "Fine-tuned on biomass"
```

`--target-agg mean` keeps per-hectare units (Mg/ha) per 160 m cell; `total` multiplies by the cell area (2.56 ha),
giving Mg per cell. Both give the same fine-tuning after the target is standardised.

`diagnose_finetune.py` is an optional check of why fine-tuning did not help (site-identity
variance ratio of the embeddings, per-site bias, target alignment).

## Design choices

- Target: daily mean of daytime GPP (≥ 6 valid hours), which removes the diurnal light cycle.
- Embedding window: mean of the 4 × 4 tokens around the tower (640 m), close to the flux footprint.
- PCA is fitted on the training sites of each fold only, so the held-out site does not leak into the features.
- Baseline ("No embedding"): the same XGBoost with weather and day of year only.
- NRMSE = RMSE / mean observed GPP of the held-out site; whiskers in the figures show the
  25th–75th percentile of the daily absolute error with the same normalisation.

## Caveats

- Four sites only; SE-Ros and SE-Svb are ~10 km apart, so when one is held out its neighbour is in training.
- The fine-tuned encoder saw the target maps (BA×H or biomass) of all four sites.
- Only cloud-free S2 dates are used (94 image pairs, 386 site-days), also for the S1-only arm.
