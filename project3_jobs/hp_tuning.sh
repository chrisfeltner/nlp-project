#!/bin/bash
#SBATCH --time=00:45:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --job-name=qwen-hp-tune
#SBATCH --output=slurm/logs/%x-%j.out

date '+[%H:%M:%S-%d/%m/%y]'

source slurm/env.sh
source activate "$ENV_PATH"

INPUT_PATH="project3_data/cross_validation_sets.pkl"
MODEL="qwen-0.5b-instruct"
BASE_OUT="results/project3/hp_tuning"
mkdir -p "${BASE_OUT}"

run_experiment () {
  TAG=$1
  LR=$2
  RANK=$3
  ALPHA=$4
  EPOCHS=$5

  echo "=== Training ${TAG} (lr=${LR}, r=${RANK}, alpha=${ALPHA}, epochs=${EPOCHS}) ==="
  python -u run_fine_tuning.py \
    --model_name "${MODEL}" \
    --instruction_variant hu \
    --max_length 4096 \
    --fold 0 \
    --input_path "${INPUT_PATH}" \
    --output_dir "${BASE_OUT}/${TAG}" \
    --use_bf16 \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --learning_rate "${LR}" \
    --r "${RANK}" \ 
    --lora_alpha "${ALPHA}" \
    --num_train_epochs "${EPOCHS}"

  echo "=== Evaluating ${TAG} on Fold 0 ==="
  python -u run_political_experiments.py \
    --model_name "${MODEL}-ft-lora" \
    --adapter_path "${BASE_OUT}/${TAG}/${MODEL}" \
    --instruction_type 0-shot \
    --instruction_variant hu \
    --fold 0 \
    --input_path "${INPUT_PATH}" \
    --output_path "${BASE_OUT}/${TAG}/eval"
}

run_experiment "baseline_lr2e-4_r8_ep1"   2e-4 8  16 1
run_experiment "lowlr_lr5e-5_r8_ep1"      5e-5 8  16 1
run_experiment "highrank_lr2e-4_r16_ep1"  2e-4 16 32 1
run_experiment "epochs_lr2e-4_r8_ep3"     2e-4 8  16 3

date '+[%H:%M:%S-%d/%m/%y]'