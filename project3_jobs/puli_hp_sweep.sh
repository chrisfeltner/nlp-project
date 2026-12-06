#!/bin/bash
# PULI LoRA hyperparameter sweep, one array task per setting in puli_hp_settings.sh.
#
# Tuned on $TUNING_PATH (env.sh): 3,000 speeches to train on and 500 held out to score, all taken from fold 0's
# TRAINING speeches, so no fold-0 validation speech is used for tuning. Each setting trains with answer-only
# loss (finetune_lora.py), then predicts the 500 held-out speeches; puli_finetune_folds.sh picks the setting
# with the best macro F1 and trains every fold with it.
#
# Submit from inside this folder, together with the fold runs so they start as soon as the sweep is done:
#   SWEEP=$(sbatch --parsable puli_hp_sweep.sh)
#   sbatch --dependency=afterany:$SWEEP puli_finetune_folds.sh
#
# 3,000 speeches at <= 2,048 tokens is ~190 optimizer steps: roughly 30-45 min per setting plus a few minutes
# to score, all four in parallel. A rerun skips settings that already finished.
#SBATCH --time=01:15:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --array=0-3
#SBATCH --job-name=puli-hp-sweep
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=chris.feltner@student.uva.nl

set -eo pipefail   # no -u: the module scripts use unset variables
date '+[%H:%M:%S-%d/%m/%y]'

source env.sh
source activate "$ENV_PATH"
export HF_HUB_OFFLINE=1
DEVICE="${DEVICE:-cuda}"   # PULI was downloaded by setup_puli.sh
source puli_hp_settings.sh

SETTING="${PULI_HP_SETTINGS[${SLURM_ARRAY_TASK_ID:-0}]}"
TAG="${SETTING%%|*}"
FLAGS="${SETTING#*|}"
OUT="results/hp_sweep/${TAG}"
echo "=== setting ${TAG}: ${FLAGS} ==="

# FLAGS / PULI_FT_COMMON are unquoted on purpose so they split into separate arguments
python -u finetune_lora.py --model_name puli-llumix-8b --input_path "${TUNING_PATH}" --fold 0 \
  --output_dir "${OUT}" --instruction_variant "${PULI_FT_VARIANT}" ${PULI_FT_COMMON} ${FLAGS}
date '+[%H:%M:%S-%d/%m/%y]'

echo "=== scoring ${TAG} on the 500 held-out tuning speeches ==="
python -u run_political_experiments.py --model_name puli-llumix-8b-ft-lora --adapter_path "${OUT}/puli-llumix-8b" \
  --input_path "${TUNING_PATH}" --fold 0 --instruction_type 0-shot --instruction_variant "${PULI_FT_VARIANT}" \
  --batch_size 4 --max_new_tokens 16 --device "${DEVICE}" --output_path "${OUT}/eval"

date '+[%H:%M:%S-%d/%m/%y]'
