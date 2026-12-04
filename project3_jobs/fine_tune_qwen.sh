#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --job-name=finetune-qwen
#SBATCH --output=slurm/logs/%x-%j.out

date '+[%H:%M:%S-%d/%m/%y]'

INPUT_PATH="nlp-project/Pickles/cross_validation_sets.pkl"
MODEL_NAME="qwen-0.5b-instruct"
OUTPUT_DIR="results/project3/lora-models"

echo "Activating environment"
source slurm/env.sh
source activate "$ENV_PATH"

echo "Starting fine-tuning: model=${MODEL_NAME}"
python -u run_fine_tuning.py \
  --model_name "${MODEL_NAME}" \
  --instruction_variant hu \
  --max_length 4096 \
  --input_path "${INPUT_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --use_bf16 \
  --per_device_train_batch_size 16 \
  --per_device_eval_batch_size 16

date '+[%H:%M:%S-%d/%m/%y]'