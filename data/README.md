# Data

Put the inputs here before running `bash run_pipeline.sh`. All locations can be changed under `paths` in `config.yaml`. Only `pairs/` is in git; everything else is
ignored because of size or licence.

| Folder | What goes in | Format | Used by |
|---|---|---|---|
| `flux/` | `se_forest_hourly.csv`: hourly GPP and weather at the four towers | CSV, one row per site and hour | `experiments` |
| `AGB/` | `SE-Htm_500x500.tif`, `SE-Nor_…`, `SE-Ros_…`, `SE-Svb_…`: above-ground biomass in Mg/ha | GeoTIFF, any CRS, float, covering at least 2.24 km around the tower | `finetune` |
| `lidar/` | raw airborne LiDAR point clouds, if you keep them here | LAS/LAZ | not used by the pipeline |
| `pairs/` | `s2_s1_pairs.csv`: S2 dates with an S1 acquisition within ± 3 days | CSV (in git) | `embed` |
| `embeddings/` | written by the pipeline (`emb_archive_*`) | NPZ + netCDF downloads | `experiments` |

## Flux table

Site names in the `site` column must match the names under `sites` in `config.yaml`.

Columns used: `site`, `time` (hourly timestamp), `GPP`, `SW_IN`, `SW_IN_POT`, `TA`, `VPD`, `EVI`, `NIRv`,
`NDWI_SWIR2`, `LST_Day`. Rows are daytime hours. The table is an extract of the FLUXtrapolation dataset
(Harvard Dataverse, doi:10.7910/DVN/Q1MPVG) for SE-Htm, SE-Nor, SE-Ros and SE-Svb;
`0_preprocessing_fluxtrapolation.ipynb` shows the extraction.

## Point clouds and biomass

The pipeline does not process point clouds. It needs one above-ground biomass raster per site (Mg/ha) in
`AGB/`, named `<site>_500x500.tif` (folder and pattern: `paths.structure` and `finetune.target` in `config.yaml`).
The rasters are derived from airborne LiDAR point clouds outside this repository; raw LAS/LAZ files can be kept in
`lidar/` for reference.

## On the EarthCODE JupyterHub

The team data are on the shared bucket. Link them instead of copying:

```bash
mkdir -p data
ln -s ~/bucket/gfm_carbon/flux data/flux
ln -s ~/data                   data/embeddings     # existing emb_archive_* folders
```
