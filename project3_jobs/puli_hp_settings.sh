# Hyperparameter settings for the PULI LoRA sweep, shared by puli_hp_sweep.sh (one array task per line) and
# puli_finetune_folds.sh (which trains all folds with the setting that scored best). Format: tag|flags.
# Informed by the Qwen2.5 sweep: learning rate mattered most (2e-4 > 5e-5) and rank 16 matched 3 epochs.
PULI_HP_SETTINGS=(
  "lr5e-5_r16|--learning_rate 5e-5 --r 16 --lora_alpha 32"
  "lr1e-4_r16|--learning_rate 1e-4 --r 16 --lora_alpha 32"
  "lr2e-4_r16|--learning_rate 2e-4 --r 16 --lora_alpha 32"
  "lr1e-4_r32|--learning_rate 1e-4 --r 32 --lora_alpha 64"
)

# Shared by the sweep, the fold runs and their evaluation, so training and evaluation prompts match
PULI_FT_COMMON="--max_length 2048 --per_device_train_batch_size 2 --gradient_accumulation_steps 8 --gradient_checkpointing --num_train_epochs 1"
PULI_FT_VARIANT="hu"   # same A/B prompt as the colleague's Qwen fine-tune, for a like-for-like comparison
