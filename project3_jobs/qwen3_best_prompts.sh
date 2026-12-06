#!/bin/bash
# Qwen3-0.6B (thinking off) on fold 0 with the prompts that worked best for PULI (see model_selection_results.ipynb),
# plus the original A/B prompt rerun with the same code, so the comparison with PULI is like-for-like.
# The model is small, so the four conditions run one after another in a single job (a few minutes each).
#
# Needs the environment from setup_puli.sh. Submit from inside this folder:
#   sbatch qwen3_best_prompts.sh
# Results go to results/model_selection/ next to PULI's; rerun the notebook to compare.
#SBATCH --time=00:40:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --job-name=qwen3-best-prompts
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
# Qwen3-0.6B (~1.5 GB) isn't in the cache setup_puli.sh filled, so this job downloads it on first use (GPU nodes
# have internet: the setup job downloaded PULI from one). Later runs reuse the cache.

MODEL="qwen3-0.6b"
OUT="${OUT:-results/model_selection}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE=4         # 16 ran out of memory: speeches of up to ~12.5k tokens; 4 worked for PULI 8B
MAX_NEW_TOKENS=16    # the answer is a letter or one word

CONDITIONS=(
  "0-shot HU A/B (baseline, same code)|--instruction_type 0-shot --instruction_variant hu"
  "0-shot HU label words, question repeated|--instruction_type 0-shot --instruction_variant hu_words --repeat_question"
  "0-shot HU label words, question repeated, logprob|--instruction_type 0-shot --instruction_variant hu_words --repeat_question --scoring logprob"
  "few-shot HU label words, question repeated, Left examples first|--instruction_type few-shot --instruction_variant hu_words --repeat_question --fewshot_source fixed --num_examples_per_class 2 --fewshot_order left_first"
)

for c in "${CONDITIONS[@]}"; do
  NAME="${c%%|*}"
  FLAGS="${c#*|}"
  echo "=== ${NAME} ==="
  # FLAGS is unquoted on purpose so it splits into separate arguments
  python -u run_political_experiments.py \
    --model_name "${MODEL}" ${FLAGS} --fold 0 --device "${DEVICE}" \
    --batch_size "${BATCH_SIZE}" --max_new_tokens "${MAX_NEW_TOKENS}" \
    --input_path "${CV_PATH}" --output_path "${OUT}"
  date '+[%H:%M:%S-%d/%m/%y]'
done
