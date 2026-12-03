# EarthCODE Hackathon Project Template

We are going to work with geospatial foundation models, carbon and other fun things. This readme is going to be updated along the way, pinky promise <3

## Using this template

1. Click on the <img height="35" alt="Use This Template" src="https://github.com/user-attachments/assets/ad4780eb-91f7-40f7-9ed8-8146972bad97" /> button in the top right of this page and choose "Create a New Repository".
2. On the next page, choose `esa-earthcode-hackathon` in the "Owner" dropdown menu.
3. Give the repository a name using the pattern `eh26_proj_[project-name]` (e.g., `eh26_proj_beautiful-ocean-data-cube`).
4. Keep visibility as Public, and click "Create repository"

## Folder Structure

* `contributor_folders` (optional) Each contributor can make a folder here and 
push their work here during the week. This will allow everyone to see each others work but prevent any merge conflicts. It is good if participants are new to collaborative coding.
* `final_notebooks` When the team develops shared final notebooks, they 
can be shared here. Make sure to communicate so that you limit merge conflicts.
* `scripts` Shared scripts or functions can be added here.
* `data` Shared dataset can be shared here. Note, do not put large datasets on GitHub. Speak to the organizers if you 
need to share large datasets. Each team member can have a version of the dataset locally in the same folder to 
preserve relative paths, but the dataset does not need to be added to git/GitHub (you can use `.gitignore`).

You can start with a simple structure and as you progress you can refine it to contain more components. [Here](https://cookiecutter-data-science.drivendata.org/#directory-structure) is an example of a more elaborate structure for a data science project.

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
## Project Name

## One-line Description

## Collaborators

| Name                | Role                |
|---------------------|---------------------|
| Participant 1       |  |
| Participant 2       |  |
| Participant 3       |  |



## Planning

* Initial idea: "short description"
* Ideation Slide: Add link
* Slack channel: eh26_proj-name
* Final presentation: Add link

## Background

## Goals

## Datasets

## Workflow/Roadmap

## Results/Findings

## Lessons Learned

## References


## Workflow

See [WORKFLOW.md](WORKFLOW.md) to run the full pipeline (`bash run_pipeline.sh`).
