# TerraMind embeddings for daily forest GPP

Do frozen or fine-tuned TerraMind embeddings of Sentinel-1 and Sentinel-2 improve daily GPP prediction
at forest sites that a model has not seen?

## Background

Eddy-covariance towers measure gross primary productivity (GPP) at single points. Upscaling to unmonitored
forest needs predictors that transfer between sites. Weather explains the daily light and temperature response,
but not differences in canopy state and structure. Earth-observation foundation models such as TerraMind
[1] compress multispectral and radar imagery into embeddings that may carry this information.

## Goals

1. Test whether frozen TerraMind embeddings add skill over weather alone for daily GPP at an unseen site.
2. Compare input modalities: Sentinel-2 only, Sentinel-1 only, and both.
3. Test whether fine-tuning TerraMind on LiDAR forest structure (basal area × height) or above-ground biomass improves
   the embeddings for GPP.

## Methodology

```mermaid
flowchart LR
    subgraph D[Input data]
        F[/ICOS flux towers<br>GPP · weather/]
        S2[/Sentinel-2 L2A/]
        S1[/Sentinel-1 GRD/]
        L[/Airborne LiDAR<br>BA×H or biomass AGB/]
    end
    subgraph P[Pre-processing]
        DG[Daily GPP<br>aggregation]
        CH[Co-registered chips<br>2.24 km · 10 m · cloud mask]
        ST[Fine-tuning target<br>mean per 160 m cell]
    end
    subgraph M[Foundation model]
        TM[TerraMind v1-tiny<br>frozen encoder<br>S2 · S1 · S2+S1]
        FT[TerraMind fine-tuning<br>target regression]
    end
    subgraph X[Feature extraction]
        EF[Embedding features<br>640 m window · PCA]
        PA[Day–image pairing<br>± 5 days]
    end
    subgraph E[Modelling and evaluation]
        XG[XGBoost<br>weather + embedding]
        CV[Leave-one-site-out<br>cross-validation]
        R([NRMSE per held-out site])
    end
    F --> DG --> PA
    S2 --> CH
    S1 --> CH
    CH --> TM --> EF --> PA --> XG --> CV --> R
    L --> ST --> FT
    CH --> FT --> EF

    classDef s2 fill:#e8f1fc,stroke:#257de0,color:#191919
    classDef s1 fill:#fdeee6,stroke:#f47230,color:#191919
    classDef lidar fill:#efecfc,stroke:#6a4ce2,color:#191919
    classDef out fill:#191919,stroke:#191919,color:#ffffff
    class S2 s2
    class S1 s1
    class L,ST,FT lidar
    class R out
```

## Run it

```bash
conda activate terramind-gpp               # environment: see Setup below
# 1. put the input data in data/              (see data/README.md)
# 2. set sites, study period and options in config.yaml
python -m gpp.config check                 # validates config.yaml and shows which inputs exist
bash run_pipeline.sh                       # all steps
bash run_pipeline.sh experiments report    # modelling only, reuses existing embeddings
```

To run for other towers, edit `sites` and `study` in `config.yaml`, put the matching flux table and
structure rasters in `data/`, and run the pipeline; no code changes are needed. Keep several setups side by side
with `GPP_CONFIG=my_config.yaml bash run_pipeline.sh`.
Steps and design choices: [WORKFLOW.md](WORKFLOW.md).

## Datasets

| Dataset | Use | Source |
|---|---|---|
| FLUXtrapolation: hourly GPP, weather and VIIRS indices at SE-Htm, SE-Nor, SE-Ros, SE-Svb | target and weather predictors | [2], [3] |
| Sentinel-2 L2A (12 bands + SCL), 2017–2019 | TerraMind input | Copernicus Data Space Ecosystem, via openEO [6] |
| Sentinel-1 GRD, σ⁰ VV/VH, terrain from Copernicus DEM GLO-30 | TerraMind input | Copernicus Data Space Ecosystem, via openEO [6], [7] |
| Airborne LiDAR basal area × height (BA×H) | fine-tuning target | project data, derived from airborne LiDAR |
| Airborne LiDAR above-ground biomass (AGB, Mg/ha) | fine-tuning target | project data, derived from airborne LiDAR |
| TerraMind v1-tiny | foundation model | [1], loaded with TerraTorch [4] |

Contains modified Copernicus Sentinel data (2017–2019).

## Results

Daily GPP, leave-one-site-out, XGBoost [5] with weather ± embedding (640 m window), mean of 3 seeds.
NRMSE = RMSE / mean observed GPP of the held-out site, pooled over all sites.

| Input | NRMSE |
|---|---|
| No embedding (weather only) | 37 % |
| Sentinel-2 embeddings | 37 % |
| **Sentinel-1 embeddings** | **27 %** |
| Sentinel-2 + Sentinel-1 embeddings | 31 % |

- Sentinel-1 embeddings give the lowest error and beat weather alone at every held-out site.
- Sentinel-2 embeddings alone add no skill at an unseen site; combining them with Sentinel-1 is worse than Sentinel-1 alone.

### Fine-tuning

Same setup, Sentinel-2 + Sentinel-1 embeddings, seed 42. Fine-tuning trains the last 2 of 12 TerraMind blocks to
predict a LiDAR target per 160 m cell (mean of the 10 m values), then re-embeds the images.

| Embeddings | SE-Htm | SE-Nor | SE-Ros | SE-Svb | All sites |
|---|---|---|---|---|---|
| No embedding | 43 % | 27 % | 39 % | 33 % | 37 % |
| Frozen TerraMind | **38 %** | **25 %** | 32 % | **20 %** | **31 %** |
| Fine-tuned on basal area × height | 41 % | 30 % | 30 % | 29 % | 34 % |
| Fine-tuned on above-ground biomass | 40 % | 27 % | **23 %** | **20 %** | **31 %** |

- Fine-tuning on basal area × height made the embeddings more site-specific and worsened GPP at three of four sites.
- Fine-tuning on biomass avoids that loss and matches the frozen model overall; it is better at SE-Ros but not at
  SE-Htm and SE-Nor. The fine-tuning saw the target maps of all sites, and SE-Ros and SE-Svb are ~10 km apart,
  so transfer to a new site is not shown yet.

Per-site tables and figures are written to `outputs/report/` by `bash run_pipeline.sh report`.

## Lessons learned

- The daily target and a footprint-sized embedding window (640 m) mattered more than the model type.
- With four sites, site identity in the embeddings is easily mistaken for transferable signal; leave-one-site-out
  evaluation and fitting PCA on training sites only are essential.
- Only cloud-free Sentinel-2 dates were used, also for the Sentinel-1-only arm; Sentinel-1 could provide far more dates.
- Caveats: four sites, and SE-Ros and SE-Svb are about 10 km apart.

## Repository structure

| Path | Content |
|---|---|
| `config.yaml` | all user settings: sites, study period, paths, thresholds, model, seeds |
| `run_pipeline.sh` | full workflow, one step per script |
| `gpp/` | shared code: config loader, chip grid, TerraMind loading, structure target |
| `scripts/` | one script per pipeline step |
| `data/` | inputs (see [data/README.md](data/README.md)); only `pairs/` is in git |
| `0_preprocessing_fluxtrapolation.ipynb` | extraction of the four sites from FLUXtrapolation |
| `environment.yml` | conda environment |

## Setup (EarthCODE JupyterHub)

Creates the `terramind-gpp` environment and registers it as a Jupyter kernel.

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

## References

1. Jakubik, J., Yang, F., Blumenstiel, B., et al. (2025). TerraMind: Large-Scale Generative Multimodality for Earth Observation. *ICCV 2025*. [arXiv:2504.11171](https://arxiv.org/abs/2504.11171)
2. Fries, A., Nelson, J. A., Jung, M., Reichstein, M., Peters, J. (2026). FLUXtrapolation: A benchmark on extrapolating ecosystem fluxes. [arXiv:2605.19812](https://arxiv.org/abs/2605.19812)
3. FLUXtrapolation dataset, Harvard Dataverse. [doi:10.7910/DVN/Q1MPVG](https://doi.org/10.7910/DVN/Q1MPVG)
4. Gomes, C., Blumenstiel, B., de Sousa Almeida, J. L., et al. (2025). TerraTorch: The Geospatial Foundation Models Toolkit. *IGARSS 2025*. [arXiv:2503.20563](https://arxiv.org/abs/2503.20563)
5. Chen, T., Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD 2016*. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)
6. Copernicus Data Space Ecosystem. https://dataspace.copernicus.eu/
7. Copernicus DEM GLO-30. [doi:10.5270/ESA-c5d3d65](https://doi.org/10.5270/ESA-c5d3d65)
