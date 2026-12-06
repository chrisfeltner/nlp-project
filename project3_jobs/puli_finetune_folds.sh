#!/bin/bash
# PULI LoRA fine-tuning on every CV fold with the best setting from puli_hp_sweep.sh, then for each fold:
#   1. evaluate on that fold's validation speeches (the cross-validation score)
#   2. fold 0 only: the full test set (1,914 speeches) with fold 0's adapter. The paraphrase robustness test
#      (1,897 speeches, original and back-translated) runs later on the winning model (TEST_SETS, see below)
#
# Submit after (or together with) the sweep, from inside this folder:
#   SWEEP=$(sbatch --parsable puli_hp_sweep.sh)
#   sbatch --dependency=afterany:$SWEEP puli_finetune_folds.sh
# afterany: starts when the sweep has ended even if one setting failed; it uses the best setting that finished.
# To force a setting instead: sbatch --export=ALL,PULI_SETTING=lr1e-4_r16 puli_finetune_folds.sh
#
# Per fold: ~13,750 speeches at <= 2,048 tokens, ~860 optimizer steps, roughly 2-3 h, then ~20 min for the fold
# evaluation; fold 0 adds ~15 min for the test set. Checkpoints every 100 steps: if a task hits the time limit,
# resubmit that fold (e.g. --array=3) and it resumes; finished steps (adapter, result files) are skipped.
#SBATCH --time=05:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --array=0-4
#SBATCH --job-name=puli-finetune
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=chris.feltner@student.uva.nl

set -eo pipefail   # no -u: the module scripts use unset variables
date '+[%H:%M:%S-%d/%m/%y]'

source env.sh
source activate "$ENV_PATH"
export HF_HUB_OFFLINE=1
DEVICE="${DEVICE:-cuda}"
source puli_hp_settings.sh
FOLD=${SLURM_ARRAY_TASK_ID:-0}

# --- pick the setting: forced with PULI_SETTING, otherwise the best macro F1 in the sweep
if [ -z "${PULI_SETTING:-}" ]; then
  PULI_SETTING=$(python - <<'EOF'
import glob, os, sys
import pandas as pd
scores = {}
for f in glob.glob("results/hp_sweep/*/eval/*_cv_scores.csv"):
    scores[os.path.basename(os.path.dirname(os.path.dirname(f)))] = pd.read_csv(f)["f1_macro"].iloc[0]
if not scores:
    sys.exit("no sweep results in results/hp_sweep/*/eval/ (did puli_hp_sweep.sh finish?)")
for tag, f1 in sorted(scores.items(), key=lambda x: -x[1]):
    print(f"  sweep {tag}: macro F1 {f1:.4f}", file=sys.stderr)
print(max(scores, key=scores.get))
EOF
)
fi
FLAGS=""
for s in "${PULI_HP_SETTINGS[@]}"; do
  [ "${s%%|*}" = "${PULI_SETTING}" ] && FLAGS="${s#*|}"
done
if [ -z "$FLAGS" ]; then
  echo "ERROR: unknown setting '${PULI_SETTING}'" >&2
  exit 1
fi
OUT="results/finetune/${PULI_SETTING}"
echo "=== fold ${FOLD}, setting ${PULI_SETTING}: ${FLAGS} ==="

# --- 1. train (skipped if this fold's adapter exists; resumes from a checkpoint otherwise)
python -u finetune_lora.py --model_name puli-llumix-8b --input_path "${CV_PATH}" --fold "${FOLD}" \
  --output_dir "${OUT}" --instruction_variant "${PULI_FT_VARIANT}" ${PULI_FT_COMMON} ${FLAGS}
date '+[%H:%M:%S-%d/%m/%y]'

EVAL_COMMON=(--model_name puli-llumix-8b-ft-lora --adapter_path "${OUT}/puli-llumix-8b"
             --instruction_type 0-shot --instruction_variant "${PULI_FT_VARIANT}" --batch_size 4 --max_new_tokens 16
             --device "${DEVICE}")

# --- 2. cross-validation score on this fold's validation speeches
CV_OUT="${OUT}/eval_cv"
if ls "${CV_OUT}"/*_fold${FOLD}.json >/dev/null 2>&1; then
  echo "fold ${FOLD} validation already scored, skipping"
else
  echo "=== fold ${FOLD}: validation speeches ==="
  python -u run_political_experiments.py "${EVAL_COMMON[@]}" --input_path "${CV_PATH}" --fold "${FOLD}" \
    --output_path "${CV_OUT}"
fi
date '+[%H:%M:%S-%d/%m/%y]'

# --- 3. test set, with fold 0's adapter only. TEST_FOLDS="0 1" adds folds; TEST_SETS="full originals paraphrases"
#     adds the paraphrase robustness test (run later on the winning model only):
#   test_full: all 1,914 test speeches; test_originals / test_paraphrases: the 1,897 paraphrase-test speeches
if [[ " ${TEST_FOLDS:-0} " == *" ${FOLD} "* ]]; then
  for SET in ${TEST_SETS:-full}; do
    case "$SET" in
      full) TEST_FILE="data/inference/test_full.pkl" ;;
      *)    TEST_FILE="data/paraphrases/${SET}_for_generation.pkl" ;;
    esac
    TEST_OUT="${OUT}/test_${SET}/adapter-fold${FOLD}"
    if ls "${TEST_OUT}"/*_foldtest.json >/dev/null 2>&1; then
      echo "test set (${SET}) already scored with fold ${FOLD}'s adapter, skipping"
      continue
    fi
    echo "=== fold ${FOLD} adapter: test set, ${SET} ==="
    python -u run_political_experiments.py "${EVAL_COMMON[@]}" --adapter_fold "${FOLD}" \
      --test_path "${TEST_FILE}" --output_path "${TEST_OUT}"
  done
else
  echo "fold ${FOLD}: no test-set runs (TEST_FOLDS=${TEST_FOLDS:-0})"
fi

date '+[%H:%M:%S-%d/%m/%y]'
