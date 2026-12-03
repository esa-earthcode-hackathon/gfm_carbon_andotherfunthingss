# TerraMind embeddings for daily forest GPP

## One-line Description

Do frozen or fine-tuned TerraMind embeddings of Sentinel-1 and Sentinel-2 improve daily GPP prediction
at forest sites that a model has not seen?

## Collaborators

| Name | Role |
|---|---|
| Kripan K C | Data pipeline, S2–S1 pairing, experiments, reproducible workflow |
| RM | Flux data, LiDAR forest structure (BA×H) |
| ZK | TerraMind |
| AB | |
| Ritwika M. | |

## Planning

* Initial idea: use geospatial foundation model embeddings to transfer GPP estimates from flux towers to unmonitored forest
* Final presentation: add link

## Background

Eddy-covariance towers measure gross primary productivity (GPP) at single points. Upscaling to unmonitored
forest needs predictors that transfer between sites. Weather explains the daily light and temperature response,
but not differences in canopy state and structure. Earth-observation foundation models such as TerraMind
(Jakubik et al., 2025) compress multispectral and radar imagery into embeddings that may carry this information.

## Goals

1. Test whether frozen TerraMind embeddings add skill over weather alone for daily GPP at an unseen site.
2. Compare input modalities: Sentinel-2 only, Sentinel-1 only, and both.
3. Test whether fine-tuning TerraMind on LiDAR forest structure (basal area × height) improves the embeddings for GPP.

## Datasets

| Dataset | Use | Source |
|---|---|---|
| ICOS eddy-covariance GPP and weather, SE-Htm, SE-Nor, SE-Ros, SE-Svb (2017–2019) | target and weather predictors | ICOS Carbon Portal |
| Sentinel-2 L2A (12 bands + SCL) | TerraMind input | Copernicus Data Space Ecosystem, openEO |
| Sentinel-1 GRD, σ⁰ VV/VH, Copernicus DEM 30 m | TerraMind input | Copernicus Data Space Ecosystem, openEO |
| Airborne LiDAR basal area × height | fine-tuning target | team (RM) |
| TerraMind v1-tiny | foundation model | IBM / ESA, via TerraTorch |

Large data are not in git: flux data, structure rasters and embeddings live on the hub bucket (`~/bucket/gfm_carbon/`).

## Workflow/Roadmap

![Methodology](docs/methodology.png)

Run the full pipeline with one command; steps, inputs and settings are in [WORKFLOW.md](WORKFLOW.md).

```bash
conda activate terramind-gpp
bash run_pipeline.sh                       # all steps
bash run_pipeline.sh experiments report    # modelling only
```

## Results/Findings

Daily GPP, leave-one-site-out, XGBoost with weather ± embedding (640 m window), mean of 3 seeds.
NRMSE = RMSE / mean observed GPP of the held-out site, pooled over all sites.

| Input | NRMSE |
|---|---|
| No embedding (weather only) | 37 % |
| Sentinel-2 embeddings | 37 % |
| **Sentinel-1 embeddings** | **27 %** |
| Sentinel-2 + Sentinel-1 embeddings | 31 % |
| Sentinel-2 + Sentinel-1, fine-tuned on BA×H | 34 % |

- Sentinel-1 embeddings give the lowest error and beat weather alone at every held-out site.
- Sentinel-2 embeddings alone add no skill at an unseen site; combining them with Sentinel-1 is worse than Sentinel-1 alone.
- Fine-tuning on forest structure made the embeddings more site-specific and did not improve GPP.

Figures and per-site tables: `outputs/report/` after `bash run_pipeline.sh report`.

## Lessons Learned

- The daily target and a footprint-sized embedding window (640 m) mattered more than the model type.
- With four sites, site identity in the embeddings is easily mistaken for transferable signal; leave-one-site-out
  evaluation and fitting PCA on training sites only are essential.
- Only cloud-free Sentinel-2 dates were used, also for the Sentinel-1-only arm; Sentinel-1 could provide far more dates.
- Caveats: four sites, and SE-Ros and SE-Svb are about 10 km apart.

## References

- Jakubik, J. et al. (2025). TerraMind: Large-Scale Generative Multimodality for Earth Observation. ICCV 2025. arXiv:2504.11171.
- Chen, T. and Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD 2016.
- ICOS Carbon Portal: https://www.icos-cp.eu/
- Copernicus Data Space Ecosystem: https://dataspace.copernicus.eu/

## Repository structure

| Path | Content |
|---|---|
| `run_pipeline.sh` | full workflow, one step per script |
| `gpp/` | shared code: site list, chip grid, TerraMind loading, structure target |
| `scripts/` | one script per pipeline step (see [WORKFLOW.md](WORKFLOW.md)) |
| `data/pairs/` | S2–S1 pair dates |
| `docs/` | methodology figure |
| `contributor_folders/` | individual work |
| `legacy/` | early prototype code, not used by the pipeline |

## Setup (EarthCODE JupyterHub)

Creates the `terramind-gpp` environment (Python 3.12, TerraTorch, xcube, odc-stac, PDAL) and registers it as a Jupyter kernel.

```bash
source /opt/conda/etc/profile.d/conda.sh
mamba env create -f environment.yml
conda activate terramind-gpp

# The hub sets PROJ_LIB globally to an old system PROJ, which breaks pyproj/terratorch.
# Point the environment and the kernel to the env's own PROJ database:
conda env config vars set PROJ_DATA=$CONDA_PREFIX/share/proj PROJ_LIB=$CONDA_PREFIX/share/proj
conda deactivate && conda activate terramind-gpp
python -m ipykernel install --user --name terramind-gpp --display-name "TerraMind GPP" \
  --env PROJ_DATA $CONDA_PREFIX/share/proj --env PROJ_LIB $CONDA_PREFIX/share/proj

# Verify (downloads TerraMind tiny on first run)
python scripts/check_terramind_env.py --model
```

Then reload JupyterLab and select the **TerraMind GPP** kernel.
