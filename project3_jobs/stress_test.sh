#!/bin/bash
# Stress test for the winning fine-tuned model (chosen on 5-fold CV), with its fold-0 adapter, the one that
# was also scored on the test set. One array task per data set:
#   0: ood_2014      OOD speeches from 2014 (3,844; May-Dec, the start of the 2014-18 parliament)
#   1: naplo_2026    2026 MP speeches (3,100; every speech labelled Right, so the result is the share
#                    predicted Right; data/inference/naplo_2026_parties.json gives each speech's party, same order)
#   2: originals     paraphrase robustness test, the 1,897 test speeches as written
#   3: paraphrases   the same 1,897 speeches back-translated HU->EN->HU
#
# Submit from inside this folder with the winner's adapter folder (the one containing fold-0/), e.g.
#   sbatch --export=ALL,ADAPTER_DIR=results/finetune/lr1e-4_r16/puli-llumix-8b stress_test.sh
#   sbatch --export=ALL,ADAPTER_DIR=results/qwen_finetune/qwen3-0.6b/epochs_lr2e-4_r8_ep3/qwen3-0.6b stress_test.sh
# The model, prompt variant and --repeat_question are read from fold-0/meta_data.json, so the prompt always
# matches training. Results go to <setting folder>/stress/<set>/. A rerun skips sets that already finished.
#
# PULI: ~25-40 min for OOD 2014, ~20-30 min for 2026, ~15 min per paraphrase set; a small Qwen is ~3x faster.
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --array=0-3
#SBATCH --job-name=stress-test
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=chris.feltner@student.uva.nl

set -eo pipefail   # no -u: the module scripts use unset variables
date '+[%H:%M:%S-%d/%m/%y]'

source env.sh
source activate "$ENV_PATH"
export HF_HUB_OFFLINE=1
DEVICE="${DEVICE:-cuda}"

if [ -z "${ADAPTER_DIR:-}" ]; then
  echo "ERROR: set ADAPTER_DIR to the winner's adapter folder, e.g. --export=ALL,ADAPTER_DIR=results/finetune/<setting>/puli-llumix-8b" >&2
  exit 1
fi
ADAPTER_DIR="${ADAPTER_DIR%/}"
META="${ADAPTER_DIR}/fold-0/meta_data.json"
if [ ! -f "$META" ] || [ ! -f "${ADAPTER_DIR}/fold-0/lora-adapter/adapter_config.json" ]; then
  echo "ERROR: no trained fold-0 adapter in ${ADAPTER_DIR} (expected fold-0/meta_data.json and fold-0/lora-adapter/)" >&2
  exit 1
fi
read -r MODEL VARIANT REPEAT <<< "$(python -c "
import json; m = json.load(open('${META}'))
print(m['model_name'], m['instruction_variant'], '--repeat_question' if m['repeat_question'] else '')")"

SETS=(ood_2014 naplo_2026 originals paraphrases)
SET="${SETS[${SLURM_ARRAY_TASK_ID:-0}]}"
case "$SET" in
  originals|paraphrases) TEST_FILE="data/paraphrases/${SET}_for_generation.pkl" ;;
  *)                     TEST_FILE="data/inference/${SET}.pkl" ;;
esac
OUT="$(dirname "${ADAPTER_DIR}")/stress/${SET}"

if ls "${OUT}"/*_foldtest.json >/dev/null 2>&1; then
  echo "${SET} already done for ${ADAPTER_DIR}, skipping"
  exit 0
fi
echo "=== ${MODEL} (fold-0 adapter in ${ADAPTER_DIR}), prompt ${VARIANT} ${REPEAT}: ${SET} ==="
# REPEAT is unquoted on purpose: empty or one flag
python -u run_political_experiments.py --model_name "${MODEL}-ft-lora" --adapter_path "${ADAPTER_DIR}" --adapter_fold 0 \
  --instruction_type 0-shot --instruction_variant "${VARIANT}" ${REPEAT} --test_path "${TEST_FILE}" \
  --batch_size 4 --max_new_tokens 16 --device "${DEVICE}" --output_path "${OUT}"

date '+[%H:%M:%S-%d/%m/%y]'
