#!/bin/bash
# One-time setup for puli_small_exp.sh, as a short job. Submit from inside this folder:
#   cd ~/project3_jobs && sbatch setup_puli.sh
#   cat logs/puli-setup-<jobid>.out          # ends with "Setup done." when everything is in place
#
# 1. Creates the conda environment from environment.yaml (or updates it to match).
# 2. Checks the packages import and PyTorch sees the GPU.
# 3. Downloads NYTK/PULI-LlumiX-Llama-3.1 (~16 GB) into the cache the experiment jobs read, and checks
#    it, so the A100 jobs never install or download anything.
# 4. Checks the cross-validation data is where the jobs look for it.
# 5. Loads the model on the A100 and answers two short speeches as a smoke test, so a broken prompt or
#    model shows up here instead of in the experiment jobs. A failure fails the job.
#
# To queue the experiments to start automatically after this, use submit_all.sh instead.
#
# Safe to resubmit: finished steps and downloaded files are skipped, so the limit is short (short jobs
# start sooner): if it runs out, resubmit and it carries on. Runs on gpu_a100 (gpu_mig is cheaper but
# often has a long queue): one A100 with up to 18 cores is billed as a quarter node, 128 SBU/h, so at
# most 30 min = 64 SBU.
#SBATCH --job-name=puli-setup
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=chris.feltner@student.uva.nl

set -eo pipefail   # no -u: the module scripts use unset variables
date '+[%H:%M:%S-%d/%m/%y]'

MODEL_ID="NYTK/PULI-LlumiX-Llama-3.1"
source env.sh

echo "== folder: $JOB_DIR"
echo "== environment: $ENV_PATH"
echo "== model cache: $HF_HOME"
df -h "$(dirname "$HF_HOME")" | tail -1

echo "== conda environment"
# needed once per account before conda will use the default channels
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1 || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >/dev/null 2>&1 || true
if [ ! -d "$ENV_PATH" ]; then
  conda env create -p "$ENV_PATH" -f environment.yaml
else
  conda env update -p "$ENV_PATH" -f environment.yaml --prune
fi
source activate "$ENV_PATH"

python - <<'EOF'
import torch, transformers, peft, accelerate, sklearn, pandas
print("torch", torch.__version__, "| built for CUDA", torch.version.cuda, "| transformers", transformers.__version__,
      "| peft", peft.__version__)
assert torch.version.cuda, "CPU-only PyTorch build: the A100 jobs would run on CPU. Fix the environment first."
assert torch.cuda.is_available(), "PyTorch doesn't see the GPU"
p = torch.cuda.get_device_properties(0)
print(f"GPU: {p.name}, {p.total_memory / 1e9:.1f} GB")
EOF

echo "== downloading $MODEL_ID"
export HF_HUB_DISABLE_XET=1   # the Xet backend can stall on large files; plain HTTP is reliable
python - "$MODEL_ID" <<'EOF'
import json, os, sys
from huggingface_hub import snapshot_download

model_id = sys.argv[1]
path = snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors"])
print("downloaded to", path)

# Check offline that everything the jobs need is there
os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoConfig, AutoTokenizer
cfg = AutoConfig.from_pretrained(model_id)
tok = AutoTokenizer.from_pretrained(model_id)
assert tok.chat_template, "tokenizer has no chat template"
index = json.load(open(os.path.join(path, "model.safetensors.index.json")))
shards = sorted(set(index["weight_map"].values()))
missing = [s for s in shards if not os.path.exists(os.path.join(path, s))]
assert not missing, f"missing weight shards: {missing}"
size = sum(os.path.getsize(os.path.join(path, s)) for s in shards) / 1e9
print(f"OK: {cfg.model_type}, {len(shards)} shards, {size:.1f} GB")
EOF
du -sh "$HF_HOME"

echo "== data"
if [ ! -f "$CV_PATH" ]; then
  echo "MISSING: $JOB_DIR/$CV_PATH. Copy the data/ folder over with the rest." >&2
  exit 1
fi
python -c "
import pickle, sys
folds = pickle.load(open(sys.argv[1], 'rb'))[0]
print(sys.argv[1] + ':', len(folds), 'folds,', len(folds[0]['validation']), 'validation speeches in fold 0')" "$CV_PATH"

echo "== smoke test"
# a failure here fails the job, so experiments queued after it (submit_all.sh) don't start
HF_HUB_OFFLINE=1 python - "$CV_PATH" <<'EOF'
import pickle, sys, torch
free, total = torch.cuda.mem_get_info()
if total < 18e9:
    print(f"skipped: this GPU has {total / 1e9:.1f} GB, the model needs ~16 GB plus room to run")
    sys.exit(0)
from run_political_experiments import INSTRUCTIONS
from utils.generate import Generation
val = pickle.load(open(sys.argv[1], "rb"))[0][0]["validation"]
short = sorted(val, key=lambda x: len(x[0]))[len(val) // 10 : len(val) // 10 + 2]   # short but not trivial
gen = Generation("puli-llumix-8b", device="cuda", max_new_tokens=20)
for variant, repeat in [("hu", False), ("hu_words", True)]:
    gen.user_suffix = INSTRUCTIONS[variant] if repeat else ""
    _, outs = gen.generate_greedy_batch([t for t, _ in short], INSTRUCTIONS[variant])
    for (t, label), out in zip(short, outs):
        print(f"[{variant}{' +repeat' if repeat else ''}] gold={'Left' if label == 0 else 'Right'} answer={out!r}")
EOF

date '+[%H:%M:%S-%d/%m/%y]'
echo "Setup done. Submit from $JOB_DIR with: sbatch --array=0 puli_small_exp.sh"
