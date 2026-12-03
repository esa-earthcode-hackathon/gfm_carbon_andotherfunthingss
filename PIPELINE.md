# Workflow: TerraMind + LiDAR + flux-tower GPP

Run everything from one config:

```bash
conda activate terramind-gpp
python -m pipeline.run --config config.yaml
```

Or from a notebook (TerraMind GPP kernel, repo root as working directory):

```python
from pipeline.run import run
result = run("config.yaml")
result["metrics"]
```

`mock:` in `config.yaml` switches synthetic data per step (`ground_data`, `sentinel`, `embed`, `lidar`, `finetune`). Turn steps to `false` one at a time as the real pieces work.

Sentinel-1: add `S1GRD` to `terramind.modalities` (e.g. `[S2L2A, S1GRD]`). S1 comes from openEO on CDSE (`sar_backscatter`, Copernicus DEM, dB), on the same 224 x 224 grid as S2. Samples without an S1 acquisition within +-6 days are dropped from every arm.

## Sentinel-2 access (CDSE, as in the EarthCODE tutorials)

`sentinel.provider: cdse` reads Sentinel-2 L2A from the Copernicus Data Space Ecosystem:
STAC search at `https://stac.dataspace.copernicus.eu/v1`, pixels streamed from CDSE S3 (`eodata.dataspace.copernicus.eu`).

One-time setup per user:
1. Create a free CDSE account and generate S3 credentials (access key + secret key).
2. Put them in `~/.env` (your home folder, **not** the repo):
   ```
   CDSE_S3_ACCESS_KEY=...
   CDSE_S3_SECRET_KEY=...
   ```
3. The pipeline loads them automatically (`pip install python-dotenv`, or export them in the shell).

`provider: earth_search` uses the AWS copy of the same data without credentials (fallback).

## Steps

| # | Step | Module | Output |
|---|------|--------|--------|
| 1 | Flux GPP + met per site/date | `ground_data.py` | sample table |
| 2 | Clear Sentinel-2 chips at each tower (STAC) | `sentinel.py` | chips `(n, 12, 224, 224)` |
| 3 | LiDAR canopy height model | `lidar.py` | CHM `(y, x)` at 10 m |
| 4 | TerraMind fine-tuned on CHM | `finetune.py` | encoder checkpoint |
| 5 | Embeddings, frozen and fine-tuned | `embed.py` | `(n, dim)` per chip |
| 6 | Predictors per arm | `features.py` | feature tables |
| 7 | Same regressor, leave-one-site-out CV | `models.py` | predictions |
| 8 | Metrics, per-site metrics, scatter plot | `evaluate.py` | csv + png |

## Contracts (what each owner delivers)

| Function | Owner | Input | Output |
|----------|-------|-------|--------|
| `ground_data.load_flux_samples(cfg)` | ground data | `paths.flux_data` or ICOS cube | DataFrame: `site_id, lat, lon, date, GPP, <met columns>` (window-averaged), optional reference column |
| `lidar.load_chm(cfg)` | LiDAR | `.laz` or CHM GeoTIFF | `xarray.DataArray (y, x)`, metres, 10 m, CRS set, `attrs["acquisition_date"]` |
| `finetune.get_finetuned_checkpoint(cfg, chm)` | fine-tuning | CHM + S2 chips | path to encoder checkpoint, or `None` |
| `models.make_regressor(cfg)` (`regressor: cnn`) | CNN | feature table | object with `fit(X, y)` / `predict(X)` |

Everything else (STAC access, embeddings, features, CV, evaluation, run orchestration) is in place.

## Plugging in your code

1. Branch: `git checkout -b <name>/<task>`
2. Replace the body below the `TODO(<owner>)` line in your module. Keep the function name and return format.
3. Test: `python -m pipeline.run` with `mock: false` for your step.
4. Push and open a pull request.

## Reproducibility

- All settings in `config.yaml`, nothing hard-coded.
- `seed` fixes Python, NumPy, scikit-learn and PyTorch.
- Each run writes to `outputs/<run_name>_<timestamp>/`: config copy, `samples.csv`, `folds.csv`, `predictions.csv`, `metrics.csv`, `metrics_per_site.csv`, `scatter.png`, `run_info.json`.
- Embedding PCA is fitted inside each CV fold on training sites only.
- Sentinel-2 chips are standardised with TerraMind v1 pre-training statistics before embedding.
