#!/usr/bin/env bash
# TerraMind embeddings -> GPP at flux tower sites: full workflow.
#
# Usage:   bash run_pipeline.sh [step ...]
# Steps:   pairs embed modality finetune experiments report      (default: all, in this order)
# Example: bash run_pipeline.sh experiments report               # re-run only the modelling part
#
# All settings (sites, study period, paths, thresholds, seeds) are in config.yaml.
# Use another settings file with:  GPP_CONFIG=my_config.yaml bash run_pipeline.sh
# Each step skips work whose output already exists, so the script can be re-run after a failure.
# The "pairs" and "embed" steps need a CDSE account (openEO login in the browser).
set -euo pipefail
cd "$(dirname "$0")"

cfg() { python -m gpp.config get "$1"; }
python -m gpp.config check > /dev/null || { python -m gpp.config check; exit 1; }   # stop on a bad config

# ----------------------------------------------------------------------------- settings (config.yaml)
FLUX="$(cfg paths.flux)"
CHM="$(cfg paths.structure)"
PAIRS="$(cfg paths.pairs)"
EMB="$(cfg paths.embeddings)"
RUNS="$(cfg paths.runs)"
REPORT="$(cfg paths.report)"
SEEDS="${SEEDS:-$(cfg experiments.seeds)}"
SETTING="$(python -c 'from gpp.config import report_setting; print(report_setting())')"

log() { printf '\n[%s] == %s\n' "$(date +%H:%M:%S)" "$*"; }
has_npz() { compgen -G "$1/*/*.npz" > /dev/null; }

check_inputs() {
    [[ -f "$FLUX" ]] || { echo "missing flux table: $FLUX (see data/README.md)"; return 1; }
    local pattern; pattern="$(cfg finetune.target.pattern)"
    compgen -G "$CHM/${pattern//\{site\}/*}" > /dev/null || echo "note: no biomass rasters ($pattern) in $CHM; the finetune step will fail"
    return 0
}

# ----------------------------------------------------------------------------- steps
step_pairs() {
    log "1. S2-S1 pair dates -> $PAIRS"
    if [[ -f "$PAIRS" ]]; then echo "exists, skipped"; return; fi
    python scripts/check_s2_s1_pairs.py
}

step_embed() {
    log "2. Frozen TerraMind S2+S1 embeddings -> $EMB/emb_archive_pairs"
    if has_npz "$EMB/emb_archive_pairs"; then echo "exists, skipped"; return; fi
    python scripts/embed_pairs.py --pairs "$PAIRS" --out "$EMB/emb_archive_pairs"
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
    log "4. Fine-tune TerraMind on biomass and re-embed -> $EMB/emb_archive_pairs_ft"
    if has_npz "$EMB/emb_archive_pairs_ft"; then echo "exists, skipped"; return; fi
    python scripts/finetune_terramind.py --archive "$EMB/emb_archive_pairs" --chm "$CHM" \
        --out "$EMB/emb_archive_pairs_ft"
}

step_experiments() {
    log "5. Experiments ($SETTING), seeds: $SEEDS"
    for arm in s2only s1only pairs pairs_ft; do
        for seed in $SEEDS; do
            dest="$RUNS/$arm/seed$seed"
            if compgen -G "$dest/experiments_*/predictions_$SETTING.csv" > /dev/null; then
                echo "$arm seed $seed exists, skipped"; continue
            fi
            python scripts/run_experiments.py --flux "$FLUX" --archive "$EMB/emb_archive_$arm" \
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
for s in "${STEPS[@]}"; do
    declare -F "step_$s" > /dev/null || { echo "unknown step: $s (use: pairs embed modality finetune experiments report)"; exit 1; }
done
check_inputs
for s in "${STEPS[@]}"; do
    "step_$s"
done
log "done"
