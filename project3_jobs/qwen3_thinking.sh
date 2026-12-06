#!/bin/bash
# Qwen3-0.6B with thinking on, fold 0, with the prompt that worked best for PULI (few-shot, label words,
# question repeated, Left examples first; see model_selection_results.ipynb). Compare with the same prompt
# without thinking in qwen3_best_prompts.sh. Separate job so both can be scheduled at once.
#
# The model reasons in <think>...</think> and then answers; only the text after </think> is parsed, and the
# full reasoning is saved in the results file ("raw"). Sampling with temperature 0.6 / top_p 0.95, as Qwen
# recommends for thinking mode.
#
# CALIBRATION RUN: how long does the reasoning get? 200 random fold-0 speeches with effectively no limit
# (32768 new tokens, Qwen3's recommended maximum). One speech at a time, so a long reasoning doesn't hold up
# others. The log prints the length distribution (median, p90/p95/p99, max) and how many were cut off; use
# it to pick --max_new_tokens for the full fold (then drop --sample_n and raise --batch_size to 16).
# ~300 tokens per speech at batch 1 is a few seconds each, so ~10-20 min plus any very long ones.
#
# Needs the environment from setup_puli.sh. Submit from inside this folder:
#   sbatch qwen3_thinking.sh
# results are written at the end, so the limit leaves room for a few long reasonings
#SBATCH --time=01:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --job-name=qwen3-thinking
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=chris.feltner@student.uva.nl

set -eo pipefail   # no -u: the module scripts use unset variables
date '+[%H:%M:%S-%d/%m/%y]'

source env.sh
source activate "$ENV_PATH"
if [ ! -f "$CV_PATH" ]; then
  echo "ERROR: $CV_PATH not found (copy the data/ folder, or set CV_PATH)" >&2
  exit 1
fi
# Qwen3-0.6B (~1.5 GB) is downloaded on first use if it isn't cached yet (GPU nodes have internet).

OUT="${OUT:-results/model_selection}"
DEVICE="${DEVICE:-cuda}"

echo "=== Qwen3-0.6B, thinking (calibration, 200 speeches): few-shot HU label words, question repeated, Left examples first ==="
python -u run_political_experiments.py \
  --model_name qwen3-0.6b --fold 0 --device "${DEVICE}" \
  --instruction_type few-shot --instruction_variant hu_words --repeat_question \
  --fewshot_source fixed --num_examples_per_class 2 --fewshot_order left_first \
  --thinking --do_sample --temperature 0.6 --top_p 0.95 --seed 0 \
  --sample_n 200 --batch_size 1 --max_new_tokens 32768 \
  --input_path "${CV_PATH}" --output_path "${OUT}"

date '+[%H:%M:%S-%d/%m/%y]'
