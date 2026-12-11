#!/usr/bin/env bash
# Full pipeline: data -> split -> GLM/GAM -> bins -> binned GLM -> neural nets (all seeds)
#                -> metrics -> Diebold-Mariano -> figures -> pure premium -> checks.
# Usage:  ./run_pipeline.sh                 (10 seeds, ~15-20 min on 2 CPU cores)
#         SEEDS=1,2 ./run_pipeline.sh       (quick test)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
SRC="$ROOT/src"
DATA_DIR=${DATA_DIR:-$ROOT/data/CASdatasets/data}
OUT_DIR=${OUT_DIR:-$ROOT/outputs}
export SEEDS=${SEEDS:-1,2,3,4,5,6,7,8,9,10}
mkdir -p "$OUT_DIR/preds" "$OUT_DIR/preds_all"; cd "$OUT_DIR"
rm -f runs.jsonl
log(){ echo; echo "== $*"; }
log "1-2 load data and split";       python3 "$SRC/01_load_data.py" "$DATA_DIR" > load.log; python3 "$SRC/02_prepare_split.py"
log "3 GLM-Raw and GAM";             Rscript "$SRC/03_fit_glm_gam.R"
log "4-5 bins";                      python3 "$SRC/04_find_bins.py"; python3 "$SRC/05_apply_bins.py"
log "6 GLM-Binned";                  Rscript "$SRC/06_fit_binned_glm.R"
log "7 neural networks (seeds $SEEDS)"
for part in freq sev; do for model in ffnn cann; do for feat in raw bin; do
  python3 "$SRC/07_train_nn.py" $part $model $feat "$SEEDS" 2>&1 | grep -vi warning
done; done; done
log "8-10 metrics";                  python3 "$SRC/08_classical_metrics.py" > classical_metrics.log; python3 "$SRC/09_summarize_seeds.py"; python3 "$SRC/10_diebold_mariano.py"
log "11 figures";                    python3 "$SRC/11_figures.py"
log "12-14 severity for all test policies"
python3 "$SRC/12_severity_bins_all_policies.py"; Rscript "$SRC/13_severity_classical_all_policies.R"
for model in ffnn cann; do for feat in raw bin; do
  python3 "$SRC/14_severity_nn_all_policies.py" sev $model $feat "$SEEDS" 2>&1 | grep -vi warning | tail -1
done; done
log "15-16 pure premium";            python3 "$SRC/15_pure_premium.py"; python3 "$SRC/16_premium_figure.py"
log "17 checks";                     python3 "$SRC/17_verify.py"
echo; echo "Done. Results and figures are in $OUT_DIR"
