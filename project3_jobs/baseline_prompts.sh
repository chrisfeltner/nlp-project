#!/bin/bash
# Prompting baselines for Llama-3.2-3B and Qwen2.5-0.5B on the corrected CV split, so they score the same 3,447
# fold-0 validation speeches as the PULI and Qwen3 runs: the colleague's five conditions (0-4) and the three
# prompt fixes that worked best for PULI (5-7). PULI's two ablations (question repeated alone, Right examples
# first) are left out. One array task per model x condition:
#   0-7: llama-3b-instruct   8-15: qwen-0.5b-instruct
#   condition 0: 0-shot hu   1: 0-shot en   2: 0-shot hu_swapped   3: few-shot hu, 1 fixed example per class
#             4: 0-shot hu, logprob   5: label words, question repeated
#             6: label words, question repeated, logprob
#             7: few-shot label words, question repeated, 2 fixed examples per class, Left examples first
#
# First, once, on the login node (Llama is gated: log in with a token from an account that has access):
#   source env.sh && source activate "$ENV_PATH"
#   hf auth login
#   HF_HUB_DISABLE_XET=1 hf download meta-llama/Llama-3.2-3B-Instruct
#   HF_HUB_DISABLE_XET=1 hf download Qwen/Qwen2.5-0.5B-Instruct
#
# Then, from inside this folder:  sbatch baseline_prompts.sh
#
# Differences from the colleague's runs besides the data: batch size 4 (the Qwen3 runs ran out of memory at 16
# on long speeches) and at most 16 generated tokens (the answer is a letter or one word), as in the PULI runs.
# A small model takes ~5-15 min per condition; a rerun skips conditions that already finished.
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --array=0-15
#SBATCH --job-name=baseline-prompts
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=chris.feltner@student.uva.nl

set -eo pipefail   # no -u: the module scripts use unset variables
date '+[%H:%M:%S-%d/%m/%y]'

source env.sh
source activate "$ENV_PATH"
export HF_HUB_OFFLINE=1   # models downloaded on the login node (see above)
DEVICE="${DEVICE:-cuda}"

MODELS=(llama-3b-instruct qwen-0.5b-instruct)
CONDITIONS=(
  "0-shot hu|--instruction_type 0-shot --instruction_variant hu|0-shot_hu_generate"
  "0-shot en|--instruction_type 0-shot --instruction_variant en|0-shot_en_generate"
  "0-shot hu swapped|--instruction_type 0-shot --instruction_variant hu_swapped|0-shot_hu_swapped_generate"
  "few-shot hu, fixed examples|--instruction_type few-shot --instruction_variant hu --fewshot_source fixed --num_examples_per_class 1|few-shot_hu_generate_left_first_fixed"
  "0-shot hu, logprob|--instruction_type 0-shot --instruction_variant hu --scoring logprob|0-shot_hu_logprob"
  "0-shot label words, question repeated|--instruction_type 0-shot --instruction_variant hu_words --repeat_question|0-shot_hu_words_generate_repeatq"
  "0-shot label words, question repeated, logprob|--instruction_type 0-shot --instruction_variant hu_words --repeat_question --scoring logprob|0-shot_hu_words_logprob_repeatq"
  "few-shot label words, question repeated, Left first|--instruction_type few-shot --instruction_variant hu_words --repeat_question --fewshot_source fixed --num_examples_per_class 2 --fewshot_order left_first|few-shot_hu_words_generate_left_first_fixed_repeatq"
)
TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
MODEL="${MODELS[$((TASK_ID / 8))]}"
IFS='|' read -r NAME FLAGS FILE_TAG <<< "${CONDITIONS[$((TASK_ID % 8))]}"
OUT="results/model_selection"

if [ -f "${OUT}/${MODEL}_${FILE_TAG}_fold0.json" ]; then
  echo "${MODEL} ${NAME} already done, skipping"
  exit 0
fi
echo "=== ${MODEL}: ${NAME} ==="
# FLAGS is unquoted on purpose so it splits into separate arguments
python -u run_political_experiments.py --model_name "${MODEL}" ${FLAGS} --fold 0 --input_path "${CV_PATH}" \
  --batch_size 4 --max_new_tokens 16 --device "${DEVICE}" --output_path "${OUT}"

date '+[%H:%M:%S-%d/%m/%y]'
