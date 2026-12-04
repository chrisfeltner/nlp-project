#!/bin/bash
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --job-name=qwen-small-exp
#SBATCH --output=slurm/logs/%x-%j.out

date '+[%H:%M:%S-%d/%m/%y]'

INPUT_PATH="project3_data/cross_validation_sets.pkl"

echo "Activating environment"
source slurm/env.sh
source activate "$ENV_PATH"

MODEL="qwen-0.5b-instruct"
OUT="results/project3/model_selection"

echo "=== 0-shot HU ==="
python -u run_political_experiments.py \
  --model_name "${MODEL}" --instruction_type 0-shot --instruction_variant hu --fold 0 \
  --input_path "${INPUT_PATH}" --output_path "${OUT}"

echo "=== 0-shot EN ==="
python -u run_political_experiments.py \
  --model_name "${MODEL}" --instruction_type 0-shot --instruction_variant en --fold 0 \
  --input_path "${INPUT_PATH}" --output_path "${OUT}"

echo "=== 0-shot HU swapped ==="
python -u run_political_experiments.py \
  --model_name "${MODEL}" --instruction_type 0-shot --instruction_variant hu_swapped --fold 0 \
  --input_path "${INPUT_PATH}" --output_path "${OUT}"

echo "=== few-shot HU, fixed examples ==="
python -u run_political_experiments.py \
  --model_name "${MODEL}" --instruction_type few-shot --instruction_variant hu \
  --fewshot_source fixed --num_examples_per_class 1 --fold 0 \
  --input_path "${INPUT_PATH}" --output_path "${OUT}"

echo "=== 0-shot HU, logprob scoring ==="
python -u run_political_experiments.py \
  --model_name "${MODEL}" --instruction_type 0-shot --instruction_variant hu --scoring logprob --fold 0 \
  --input_path "${INPUT_PATH}" --output_path "${OUT}"

date '+[%H:%M:%S-%d/%m/%y]'