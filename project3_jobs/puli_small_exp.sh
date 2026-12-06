#!/bin/bash
# Fold 0 of the CV set with PULI-LlumiX-Llama-3.1 8B (NYTK/PULI-LlumiX-Llama-3.1: Llama 3.1 8B Instruct
# continually pretrained on Hungarian). Tasks 0-4 are the same five conditions as qwen_small_exp.sh;
# tasks 5-7 try two prompt fixes against the model answering with whichever letter it saw last:
#   --repeat_question  the instruction again after the speech, right before "Answer:"
#   hu_words           answer "Baloldal"/"Jobboldal" instead of A/B
# tasks 8-9 combine both fixes with few-shot (2 hand-written examples per class), with the examples in
# both orders, since the last example's label may pull the answer the same way the last option does.
#
# First, once: sbatch setup_puli.sh  (environment, model download, data check, smoke test)
#
# Submit from inside this folder (Slurm writes the logs to logs/ relative to it).
# One array task per condition, so they run in parallel and a failure only loses one condition:
#   sbatch puli_small_exp.sh              # all ten
#   sbatch --array=0 puli_small_exp.sh    # one, to check speed first
#   sbatch --array=5-9 puli_small_exp.sh  # just the prompt fixes
#
# Fold 0 is 3,447 speeches, ~5.5M tokens with the prompt, ~10.7M once batches are padded to their
# longest speech: ~25-35 min of compute per condition plus model loading. 1 h leaves room; a task that
# hits it loses its results (they're written at the end), so check the speed of the first one.
# Batch size 4 instead of 16: an 8B model's KV cache for 16 speeches of up to 12k tokens doesn't fit
# next to the 16 GB of weights. MAX_NEW_TOKENS=16: the answer is a letter or one word; without a cap a
# model that explains its answer could add up to 2 h per condition.
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --array=0-9
#SBATCH --job-name=puli-small-exp
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=chris.feltner@student.uva.nl

set -eo pipefail   # no -u: the module scripts use unset variables
date '+[%H:%M:%S-%d/%m/%y]'

source env.sh
source activate "$ENV_PATH"
# The model was downloaded by setup_puli.sh; fail fast instead of downloading on a GPU node
export HF_HUB_OFFLINE=1
if [ ! -f "$CV_PATH" ]; then
  echo "ERROR: $CV_PATH not found (copy the data/ folder, or set CV_PATH)" >&2
  exit 1
fi

MODEL="puli-llumix-8b"
OUT="results/model_selection"
BATCH_SIZE=4
MAX_NEW_TOKENS=16

CONDITIONS=(
  "0-shot HU|--instruction_type 0-shot --instruction_variant hu"
  "0-shot EN|--instruction_type 0-shot --instruction_variant en"
  "0-shot HU swapped|--instruction_type 0-shot --instruction_variant hu_swapped"
  "few-shot HU, fixed examples|--instruction_type few-shot --instruction_variant hu --fewshot_source fixed --num_examples_per_class 1"
  "0-shot HU, logprob scoring|--instruction_type 0-shot --instruction_variant hu --scoring logprob"
  "0-shot HU, question repeated|--instruction_type 0-shot --instruction_variant hu --repeat_question"
  "0-shot HU label words, question repeated|--instruction_type 0-shot --instruction_variant hu_words --repeat_question"
  "0-shot HU label words, question repeated, logprob|--instruction_type 0-shot --instruction_variant hu_words --repeat_question --scoring logprob"
  "few-shot HU label words, question repeated, Left examples first|--instruction_type few-shot --instruction_variant hu_words --repeat_question --fewshot_source fixed --num_examples_per_class 2 --fewshot_order left_first"
  "few-shot HU label words, question repeated, Right examples first|--instruction_type few-shot --instruction_variant hu_words --repeat_question --fewshot_source fixed --num_examples_per_class 2 --fewshot_order right_first"
)
TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
NAME="${CONDITIONS[$TASK_ID]%%|*}"
FLAGS="${CONDITIONS[$TASK_ID]#*|}"

echo "=== ${NAME} (data: ${CV_PATH}) ==="
# FLAGS is unquoted on purpose so it splits into separate arguments
python -u run_political_experiments.py \
  --model_name "${MODEL}" ${FLAGS} --fold 0 --batch_size "${BATCH_SIZE}" --max_new_tokens "${MAX_NEW_TOKENS}" \
  --input_path "${CV_PATH}" --output_path "${OUT}"

date '+[%H:%M:%S-%d/%m/%y]'
