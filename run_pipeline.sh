#!/usr/bin/env bash
# TerraMind embeddings -> daily GPP at ICOS forest sites: full workflow.
#
# Usage:   bash run_pipeline.sh [step ...]
# Steps:   pairs embed modality finetune experiments report      (default: all, in this order)
# Example: bash run_pipeline.sh experiments report               # re-run only the modelling part
#
# Each step skips work whose output already exists, so the script can be re-run after a failure.
# Requirements: conda env "terramind-gpp" (environment.yml), the input data in data/ (see data/README.md),
# and a CDSE account (openEO login in a browser) for the "pairs" and "embed" steps.
# Settings below can be overridden from the shell, e.g.
#   SEEDS="42 1 2" bash run_pipeline.sh experiments report
set -euo pipefail
cd "$(dirname "$0")"

# ----------------------------------------------------------------------------- settings
FLUX="${FLUX:-data/flux/se_forest_hourly.csv}"      # hourly GPP + weather (FLUXtrapolation extract)
CHM="${CHM:-data/structure}"                         # <site>_BAxHeight.tif rasters (from LiDAR)
PAIRS="${PAIRS:-data/pairs/s2_s1_pairs.csv}"         # S2-S1 pair dates (in git)
EMB="${EMB:-data/embeddings}"                        # embedding archives (generated, not in git)
RUNS="${RUNS:-outputs/runs}"                                        # experiment results
REPORT="${REPORT:-outputs/report}"                                  # final tables and figures
SEEDS="${SEEDS:-42}"
MIN_CLEAR="${MIN_CLEAR:-0.85}"

EXP_ARGS=(--flux "$FLUX" --scales daily --gaps 5 --windows 2 3 --cv loso)

log() { printf '\n[%s] == %s\n' "$(date +%H:%M:%S)" "$*"; }
has_npz() { compgen -G "$1/*/*.npz" > /dev/null; }

# ----------------------------------------------------------------------------- steps
check_inputs() {
    local missing=0
    [[ -f "$FLUX" ]] || { echo "missing flux table: $FLUX (see data/README.md)"; missing=1; }
    compgen -G "$CHM/*_BAxHeight.tif" > /dev/null || echo "note: no structure rasters in $CHM; the finetune step will fail"
    return $missing
}

step_pairs() {
    log "1. S2-S1 pair dates -> $PAIRS"
    if [[ -f "$PAIRS" ]]; then echo "exists, skipped"; return; fi
    mkdir -p "$(dirname "$PAIRS")"
    python scripts/check_s2_s1_pairs.py          # writes data/pairs/s2_s1_pairs.csv
}

step_embed() {
    log "2. Frozen TerraMind S2+S1 embeddings -> $EMB/emb_archive_pairs"
    if has_npz "$EMB/emb_archive_pairs"; then echo "exists, skipped"; return; fi
    python scripts/embed_pairs.py --pairs "$PAIRS" --min-clear "$MIN_CLEAR" --out "$EMB/emb_archive_pairs"
}

step_modality() {
    log "3. Single-modality embeddings (same dates, cached downloads)"
    for m in S2L2A:s2only S1GRD:s1only; do
        mod="${m%%:*}"; name="${m##*:}"
        if has_npz "$EMB/emb_archive_$name"; then echo "$name exists, skipped"; continue; fi
        python scripts/embed_modality.py --src "$EMB/emb_archive_pairs" --modalities "$mod" \
            --out "$EMB/emb_archive_$name"
    done
}

step_finetune() {
    log "4. Fine-tune TerraMind on BAxHeight and re-embed -> $EMB/emb_archive_pairs_ft"
    if has_npz "$EMB/emb_archive_pairs_ft"; then echo "exists, skipped"; return; fi
    python scripts/finetune_terramind.py --archive "$EMB/emb_archive_pairs" --chm "$CHM" \
        --unfreeze 2 --epochs 15 --out "$EMB/emb_archive_pairs_ft"
}

step_experiments() {
    log "5. Leave-one-site-out experiments, seeds: $SEEDS"
    for arm in s2only s1only pairs pairs_ft; do
        for seed in $SEEDS; do
            dest="$RUNS/$arm/seed$seed"
            if compgen -G "$dest/experiments_*/predictions_loso_daily_gap5.csv" > /dev/null; then
                echo "$arm seed $seed exists, skipped"; continue
            fi
            python scripts/run_experiments.py --archive "$EMB/emb_archive_$arm" "${EXP_ARGS[@]}" \
                --seed "$seed" --out "$dest"
        done
    done
}

step_report() {
    log "6. Tables and figures -> $REPORT"
    python scripts/modality_report.py \
        --s2   "$RUNS"/s2only/seed*/experiments_* \
        --s1   "$RUNS"/s1only/seed*/experiments_* \
        --s2s1 "$RUNS"/pairs/seed*/experiments_* \
        --ft   "$RUNS"/pairs_ft/seed*/experiments_* \
        --out  "$REPORT"
}

# ----------------------------------------------------------------------------- run
STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=(pairs embed modality finetune experiments report)
check_inputs
for s in "${STEPS[@]}"; do
    declare -F "step_$s" > /dev/null || { echo "unknown step: $s"; exit 1; }
    "step_$s"
done
log "done"
