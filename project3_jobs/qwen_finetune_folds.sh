#!/bin/bash
# Qwen2.5-0.5B and Qwen3-0.6B LoRA fine-tuning on every CV fold with each model's best setting from
# qwen_hp_sweep.sh, then for each fold:
#   1. evaluate on that fold's validation speeches (the cross-validation score)
#   2. fold 0 only: the full test set (1,914 speeches) with fold 0's adapter. The paraphrase robustness test
#      (1,897 speeches, original and back-translated) runs later on the winning model (TEST_SETS, see below)
# One array task per model x fold:  0-4: qwen-0.5b-instruct folds 0-4   5-9: qwen3-0.6b folds 0-4
#
# The sweep already trained and scored fold 0 with every setting, so fold 0 reuses the winning setting's adapter
# and score (copied, not retrained); folds 1-4 train with exactly the same arguments, read from that run's
# meta_data.json.
#
# Submit together with the sweep so it starts when the sweep has ended (afterany: uses the best setting that
# finished even if another failed):
#   sbatch --dependency=afterany:<qwen sweep job id> qwen_finetune_folds.sh
# One model only:      sbatch --array=5-9 ... (Qwen3)   or   --array=0-4 (Qwen2.5)
# Force a setting:     sbatch --export=ALL,QWEN_SETTING=highrank_lr2e-4_r16_ep1 --array=5-9 qwen_finetune_folds.sh
#
# Per fold ~20 min training per epoch (Qwen2.5) or ~35 (Qwen3), so up to ~1h45 for a 3-epoch setting, plus
# ~10-15 min to score the fold; fold 0 adds ~5-10 min for the test set. Checkpoints every 100 steps: a task that
# hits the time limit resumes when resubmitted (e.g. --array=7); finished steps are skipped.
#SBATCH --time=03:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --array=0-9
#SBATCH --job-name=qwen-finetune
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=chris.feltner@student.uva.nl

set -eo pipefail   # no -u: the module scripts use unset variables
date '+[%H:%M:%S-%d/%m/%y]'

source env.sh
source activate "$ENV_PATH"
export HF_HUB_OFFLINE=1   # the sweep downloaded both models
DEVICE="${DEVICE:-cuda}"

MODELS=(qwen-0.5b-instruct qwen3-0.6b)
TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
MODEL="${MODELS[$((TASK_ID / 5))]}"
FOLD=$((TASK_ID % 5))
SWEEP_DIR="results/qwen_hp_sweep/${MODEL}"

# --- pick the setting: forced with QWEN_SETTING, otherwise this model's best macro F1 in the sweep
if [ -z "${QWEN_SETTING:-}" ]; then
  QWEN_SETTING=$(python - "${SWEEP_DIR}" <<'EOF'
import glob, os, sys
import pandas as pd
scores = {}
for f in glob.glob(os.path.join(sys.argv[1], "*", "eval", "*_cv_scores.csv")):
    scores[os.path.basename(os.path.dirname(os.path.dirname(f)))] = pd.read_csv(f)["f1_macro"].iloc[0]
if not scores:
    sys.exit(f"no sweep results in {sys.argv[1]}/*/eval/ (did qwen_hp_sweep.sh finish?)")
for tag, f1 in sorted(scores.items(), key=lambda x: -x[1]):
    print(f"  sweep {tag}: macro F1 {f1:.4f}", file=sys.stderr)
print(max(scores, key=scores.get))
EOF
)
fi
RUN="${SWEEP_DIR}/${QWEN_SETTING}"
META="${RUN}/${MODEL}/fold-0/meta_data.json"
if [ ! -f "$META" ]; then
  echo "ERROR: no finished sweep run for ${MODEL} ${QWEN_SETTING} (${META} missing)" >&2
  exit 1
fi
# The sweep run's own training arguments, so every fold trains exactly like the fold-0 run that won
TRAIN_FLAGS=$(python -c "
import json; m = json.load(open('${META}'))
keys = ['max_length', 'learning_rate', 'num_train_epochs', 'per_device_train_batch_size',
        'gradient_accumulation_steps', 'warmup_ratio', 'r', 'lora_alpha', 'lora_dropout', 'instruction_variant']
flags = [f'--{k} {m[k]}' for k in keys] + ['--target_modules ' + ' '.join(m['target_modules'])]
if m['gradient_checkpointing']: flags.append('--gradient_checkpointing')
if m['repeat_question']: flags.append('--repeat_question')
print(' '.join(flags))")
VARIANT=$(python -c "import json; print(json.load(open('${META}'))['instruction_variant'])")
OUT="results/qwen_finetune/${MODEL}/${QWEN_SETTING}"
echo "=== ${MODEL} fold ${FOLD}, setting ${QWEN_SETTING}: ${TRAIN_FLAGS} ==="

# --- 1. train; fold 0 reuses the sweep's adapter and validation score
mkdir -p "${OUT}/${MODEL}" "${OUT}/eval_cv/fold0"
if [ "${FOLD}" = "0" ] && [ ! -d "${OUT}/${MODEL}/fold-0" ]; then
  echo "fold 0: reusing the sweep's adapter and score from ${RUN}"
  cp -r "${RUN}/${MODEL}/fold-0" "${OUT}/${MODEL}/fold-0"
  rm -rf "${OUT}/${MODEL}/fold-0/checkpoints"
  cp "${RUN}"/eval/*_fold0.json "${RUN}"/eval/*_cv_scores.csv "${OUT}/eval_cv/fold0/"
fi
# FLAGS unquoted on purpose so they split into separate arguments
python -u finetune_lora.py --model_name "${MODEL}" --input_path "${CV_PATH}" --fold "${FOLD}" \
  --output_dir "${OUT}" ${TRAIN_FLAGS}
date '+[%H:%M:%S-%d/%m/%y]'

EVAL_COMMON=(--model_name "${MODEL}-ft-lora" --adapter_path "${OUT}/${MODEL}" --instruction_type 0-shot
             --instruction_variant "${VARIANT}" --batch_size 4 --max_new_tokens 16 --device "${DEVICE}")

# --- 2. cross-validation score on this fold's validation speeches (own folder per fold: every fold writes a
#     _cv_scores.csv with the same name, so a shared folder would keep only the last fold's)
if ls "${OUT}/eval_cv/fold${FOLD}"/*_fold${FOLD}.json >/dev/null 2>&1; then
  echo "fold ${FOLD} validation already scored, skipping"
else
  echo "=== ${MODEL} fold ${FOLD}: validation speeches ==="
  python -u run_political_experiments.py "${EVAL_COMMON[@]}" --input_path "${CV_PATH}" --fold "${FOLD}" \
    --output_path "${OUT}/eval_cv/fold${FOLD}"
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
    echo "=== ${MODEL} fold ${FOLD} adapter: test set, ${SET} ==="
    python -u run_political_experiments.py "${EVAL_COMMON[@]}" --adapter_fold "${FOLD}" \
      --test_path "${TEST_FILE}" --output_path "${TEST_OUT}"
  done
else
  echo "fold ${FOLD}: no test-set runs (TEST_FOLDS=${TEST_FOLDS:-0})"
fi

date '+[%H:%M:%S-%d/%m/%y]'
