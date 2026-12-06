# Shared settings for the Project 3 cluster scripts. Everything lives in this folder (code, data, logs,
# results, model cache), so it can be copied to the cluster on its own. Run every script from inside it,
# including sbatch, because Slurm writes the job logs to logs/ relative to where sbatch is run:
#   cd ~/project3_jobs && source env.sh
#
# Override any of these by exporting them first, e.g. ENV_PATH=~/envs/other sbatch ...

# In a job, SLURM_SUBMIT_DIR is the folder sbatch was run from; on the login node, the current folder
export JOB_DIR="${JOB_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [ ! -f "$JOB_DIR/run_political_experiments.py" ]; then
  echo "ERROR: $JOB_DIR is not the project3_jobs folder (no run_political_experiments.py). cd into it first." >&2
  return 1 2>/dev/null || exit 1
fi

export ENV_PATH="${ENV_PATH:-$HOME/envs/nlp-project3}"   # conda environment, built by setup_puli.sh
export HF_HOME="${HF_HOME:-$JOB_DIR/.hf_cache}"           # model downloads, filled by setup_puli.sh
# Corrected CV split (test speeches held out, ~3,444 validation speeches per fold)
export CV_PATH="${CV_PATH:-$HOME/nlp-project/Pickles/Golden/cross_validation_sets.pkl}"
# PULI hyperparameter sweep split: 3,000 + 500 speeches from fold 0's training speeches
export TUNING_PATH="${TUNING_PATH:-$HOME/nlp-project/Pickles/Golden/tuning_split.pkl}"
for f in "$CV_PATH" "$TUNING_PATH"; do
  if [ ! -f "$f" ]; then
    echo "ERROR: $f not found (set CV_PATH / TUNING_PATH to the right file)" >&2
    return 1 2>/dev/null || exit 1
  fi
done

module purge
module load 2025
module load Anaconda3/2025.06-1

# transformers 5 swaps in optimised "hub kernels" downloaded from Hugging Face on CUDA. The jobs run offline,
# and training needs a kernel (kernels-community/rotary) that was never cached, so training failed at step 0.
# NO = use the standard PyTorch layers (same results, slightly slower).
export USE_HUB_KERNELS=NO
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# lets PyTorch reuse fragmented GPU memory (suggested by an out-of-memory error on long speeches)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$JOB_DIR"
mkdir -p logs results
