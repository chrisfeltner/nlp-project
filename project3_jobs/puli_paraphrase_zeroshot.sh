#!/bin/bash
# Paraphrase robustness test for PULI without fine-tuning: its two best prompts from model selection, each on the
# 1,897 test speeches in their original form and back-translated (data/paraphrases/). One array task per prompt.
#   0: zero-shot, label words, question repeated, logprob   (F1 0.584 on fold 0, never invalid)
#   1: few-shot, label words, question repeated, Left first (F1 0.596 on fold 0, the best)
#
# Submit from inside this folder:  sbatch puli_paraphrase_zeroshot.sh
# 1,897 speeches take ~10-12 min per run on an A100; two runs per task.
#SBATCH --time=00:45:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --array=0-1
#SBATCH --job-name=puli-paraphrase-zeroshot
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=chris.feltner@student.uva.nl

set -eo pipefail   # no -u: the module scripts use unset variables
date '+[%H:%M:%S-%d/%m/%y]'

source env.sh
source activate "$ENV_PATH"
export HF_HUB_OFFLINE=1
DEVICE="${DEVICE:-cuda}"

CONDITIONS=(
  "zero-shot label words, question repeated, logprob|--instruction_type 0-shot --instruction_variant hu_words --repeat_question --scoring logprob"
  "few-shot label words, question repeated, Left first|--instruction_type few-shot --instruction_variant hu_words --repeat_question --fewshot_source fixed --num_examples_per_class 2 --fewshot_order left_first"
)
TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
NAME="${CONDITIONS[$TASK_ID]%%|*}"
FLAGS="${CONDITIONS[$TASK_ID]#*|}"

for SET in originals paraphrases; do
  echo "=== ${NAME}: test set, ${SET} ==="
  # FLAGS is unquoted on purpose so it splits into separate arguments
  python -u run_political_experiments.py --model_name puli-llumix-8b ${FLAGS} \
    --test_path "data/paraphrases/${SET}_for_generation.pkl" --batch_size 4 --max_new_tokens 16 --device "${DEVICE}" \
    --output_path "results/paraphrase_test/zeroshot/${SET}"
  date '+[%H:%M:%S-%d/%m/%y]'
done
