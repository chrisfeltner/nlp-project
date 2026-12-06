#!/bin/bash
# Qwen2.5-0.5B and Qwen3-0.6B LoRA hyperparameter sweep on the corrected CV split (data/cross_validation_sets.pkl):
# the colleague's four settings for each model, retrained with answer-only loss (finetune_lora.py, the same
# trainer as the PULI runs). One array task per model x setting:
#   0-3: qwen-0.5b-instruct   4-7: qwen3-0.6b
# Each task trains on fold 0's training speeches, then scores fold 0's validation speeches with the same
# 0-shot hu A/B prompt the model was trained on.
#
# Submit from inside this folder:  sbatch qwen_hp_sweep.sh
# One setting only:                sbatch --array=7 qwen_hp_sweep.sh
# A rerun skips anything that already finished (adapter, scores) and resumes training from a checkpoint.
#
# Expected (previous runs of these settings): ~20 min training per epoch for Qwen2.5, ~35 for Qwen3, so the
# 3-epoch settings take ~1-1h45, plus ~10-15 min to score 3,447 speeches.
#SBATCH --time=02:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --array=0-7
#SBATCH --job-name=qwen-hp-sweep
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=chris.feltner@student.uva.nl

set -eo pipefail   # no -u: the module scripts use unset variables
date '+[%H:%M:%S-%d/%m/%y]'

source env.sh
source activate "$ENV_PATH"
DEVICE="${DEVICE:-cuda}"

MODELS=(qwen-0.5b-instruct qwen3-0.6b)
# The colleague's grid: tag|flags. Effective batch 16 and no warmup as in their runs; 2 x 8 accumulation instead
# of 16 x 1 keeps the logits within an A100's 40 GB: at batch 8 they alone needed 18.5 GiB (8 x 4,096 tokens x
# 151,936-token vocabulary x 4 bytes) and ran out of memory; at batch 2 they are ~4.6 GiB.
SETTINGS=(
  "baseline_lr2e-4_r8_ep1|--learning_rate 2e-4 --r 8 --lora_alpha 16 --num_train_epochs 1"
  "lowlr_lr5e-5_r8_ep1|--learning_rate 5e-5 --r 8 --lora_alpha 16 --num_train_epochs 1"
  "highrank_lr2e-4_r16_ep1|--learning_rate 2e-4 --r 16 --lora_alpha 32 --num_train_epochs 1"
  "epochs_lr2e-4_r8_ep3|--learning_rate 2e-4 --r 8 --lora_alpha 16 --num_train_epochs 3"
)
COMMON="--max_length 4096 --per_device_train_batch_size 2 --gradient_accumulation_steps 8 --warmup_ratio 0 --gradient_checkpointing"

TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
MODEL="${MODELS[$((TASK_ID / 4))]}"
SETTING="${SETTINGS[$((TASK_ID % 4))]}"
TAG="${SETTING%%|*}"
FLAGS="${SETTING#*|}"
OUT="results/qwen_hp_sweep/${MODEL}/${TAG}"
echo "=== ${MODEL}, setting ${TAG}: ${FLAGS} ==="

# Download the model once; the lock stops parallel tasks from downloading the same files at the same time
if [ "${HF_HUB_OFFLINE:-0}" != "1" ]; then
  mkdir -p "$HF_HOME"
  MODEL_ID=$(python -c "from utils.generate import MODEL_IDS; print(MODEL_IDS['${MODEL}'])")
  HF_HUB_DISABLE_XET=1 flock "$HF_HOME/.lock-${MODEL}" \
    python -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_ID}')"
fi
export HF_HUB_OFFLINE=1

# FLAGS / COMMON are unquoted on purpose so they split into separate arguments
python -u finetune_lora.py --model_name "${MODEL}" --input_path "${CV_PATH}" --fold 0 \
  --output_dir "${OUT}" --instruction_variant hu ${COMMON} ${FLAGS}
date '+[%H:%M:%S-%d/%m/%y]'

if ls "${OUT}"/eval/*_fold0.json >/dev/null 2>&1; then
  echo "${TAG} already scored, skipping"
else
  echo "=== scoring ${MODEL} ${TAG} on fold 0's validation speeches ==="
  python -u run_political_experiments.py --model_name "${MODEL}-ft-lora" --adapter_path "${OUT}/${MODEL}" \
    --input_path "${CV_PATH}" --fold 0 --instruction_type 0-shot --instruction_variant hu \
    --batch_size 4 --max_new_tokens 16 --device "${DEVICE}" --output_path "${OUT}/eval"
fi

date '+[%H:%M:%S-%d/%m/%y]'
