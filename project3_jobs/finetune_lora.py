"""LoRA fine-tuning for the Left/Right classification, with the loss on the answer only.

Each training example is the exact prompt run_political_experiments.py uses at evaluation (same chat template,
instruction variant and --repeat_question), followed by the answer (A/B or the label word) and the end-of-turn
token. Only the answer and end-of-turn tokens are trained on; the instruction and speech are masked out, so
the training signal goes into the decision instead of into modelling the speech text.

Writes {output_dir}/{model_name}/fold-{fold}/lora-adapter, the layout run_political_experiments.py loads with
--model_name <model>-ft-lora --adapter_path {output_dir}/{model_name}. Checkpoints go to .../checkpoints and an
interrupted run resumes from the latest one when started again; a finished run (adapter present) is skipped.

    python finetune_lora.py --model_name puli-llumix-8b --fold 0 --input_path data/cross_validation_sets.pkl \
        --output_dir results/finetune --learning_rate 1e-4 --r 16 --lora_alpha 32 --gradient_checkpointing
"""
import argparse
import json
import os
import pickle
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from run_political_experiments import INSTRUCTIONS, LABEL_TO_LETTER_BY_VARIANT
from utils.generate import MODEL_IDS


def user_content(speech, suffix):
    # must match Generation._prompt_ids in utils/generate.py
    return f"Input: {speech}\n\n{suffix}\nAnswer:" if suffix else f"Input: {speech}\nAnswer:"


def prompt_ids(tokenizer, instruction, speech, suffix):
    messages = [{"role": "system", "content": instruction}, {"role": "user", "content": user_content(speech, suffix)}]
    t = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, enable_thinking=False)
    if isinstance(t, dict) or hasattr(t, "input_ids"):
        t = t["input_ids"]
    if len(t) > 0 and isinstance(t[0], list):
        t = t[0]
    return list(t)


def build_examples(tokenizer, pairs, variant, repeat_question, max_length):
    """(speech, label_id) pairs -> {input_ids, labels} with the prompt masked (-100). Long speeches are cut so
    that prompt + answer fit in max_length; the instruction and answer are never cut."""
    instruction = INSTRUCTIONS[variant]
    suffix = instruction if repeat_question else ""
    answers = {label: tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
               for label, text in LABEL_TO_LETTER_BY_VARIANT[variant].items()}
    overhead = len(prompt_ids(tokenizer, instruction, "", suffix)) + max(len(a) for a in answers.values())
    budget = max_length - overhead
    examples, n_cut = [], 0
    for speech, label in pairs:
        ids = tokenizer.encode(speech, add_special_tokens=False)
        if len(ids) > budget:
            speech, n_cut = tokenizer.decode(ids[:budget], skip_special_tokens=True), n_cut + 1
        p = prompt_ids(tokenizer, instruction, speech, suffix)
        a = answers[label]
        examples.append({"input_ids": p + a, "labels": [-100] * len(p) + a})
    print(f"{len(examples)} examples, {n_cut} speeches cut to fit max_length {max_length}", flush=True)
    return examples


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(x["input_ids"]) for x in batch)
        pad = lambda seq, v: seq + [v] * (n - len(seq))   # right padding for training
        return {
            "input_ids": torch.tensor([pad(x["input_ids"], self.pad_id) for x in batch]),
            "labels": torch.tensor([pad(x["labels"], -100) for x in batch]),
            "attention_mask": torch.tensor([[1] * len(x["input_ids"]) + [0] * (n - len(x["input_ids"])) for x in batch]),
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", required=True, choices=list(MODEL_IDS))
    ap.add_argument("--input_path", default="data/cross_validation_sets.pkl")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--instruction_variant", default="hu", choices=list(INSTRUCTIONS))
    ap.add_argument("--repeat_question", action="store_true")
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--learning_rate", type=float, default=1e-4)
    ap.add_argument("--num_train_epochs", type=float, default=1)
    ap.add_argument("--per_device_train_batch_size", type=int, default=2)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=8)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    ap.add_argument("--gradient_checkpointing", action="store_true", help="needed for 8B models on a 40 GB A100")
    ap.add_argument("--save_steps", type=int, default=100, help="checkpoint every N optimizer steps (for resuming)")
    ap.add_argument("--max_steps", type=int, default=-1, help="stop after N steps (quick tests)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    fold_dir = os.path.join(args.output_dir, args.model_name, f"fold-{args.fold}")
    adapter_dir = os.path.join(fold_dir, "lora-adapter")
    if os.path.exists(os.path.join(adapter_dir, "adapter_config.json")):
        print(f"{adapter_dir} exists: already trained, skipping")
        return

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    with open(args.input_path, "rb") as f:
        sets = pickle.load(f)
    folds = sets[0] if isinstance(sets, list) else sets
    train_pairs = list(folds[args.fold]["training"])
    random.Random(args.seed).shuffle(train_pairs)

    mid = MODEL_IDS[args.model_name]
    tokenizer = AutoTokenizer.from_pretrained(mid)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = build_examples(tokenizer, train_pairs, args.instruction_variant, args.repeat_question, args.max_length)

    use_bf16 = args.device == "cuda" and torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16 if use_bf16 else torch.float32)
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.enable_input_require_grads()   # lets gradients reach the LoRA layers through checkpointed blocks
    model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                                             target_modules=args.target_modules, bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    steps_per_epoch = -(-len(examples) // (args.per_device_train_batch_size * args.gradient_accumulation_steps))
    total_steps = args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.num_train_epochs)
    ckpt_dir = os.path.join(fold_dir, "checkpoints")
    training_args = TrainingArguments(
        output_dir=ckpt_dir,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="linear",
        warmup_steps=max(1, int(args.warmup_ratio * total_steps)),
        bf16=use_bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        logging_steps=10,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=1,
        eval_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
        use_cpu=args.device == "cpu",
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=examples,
                      data_collator=Collator(tokenizer.pad_token_id))
    resume = os.path.isdir(ckpt_dir) and any(d.startswith("checkpoint-") for d in os.listdir(ckpt_dir))
    print(f"training {args.model_name} fold {args.fold}: {len(examples)} examples, {total_steps} steps"
          f"{' (resuming from checkpoint)' if resume else ''}", flush=True)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=True if resume else None)

    os.makedirs(fold_dir, exist_ok=True)
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    with open(os.path.join(fold_dir, "trainer_log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    with open(os.path.join(fold_dir, "meta_data.json"), "w") as f:
        json.dump({**vars(args), "model_id": mid, "n_train": len(examples), "total_steps": total_steps,
                   "train_minutes": round((time.time() - t0) / 60, 1)}, f, indent=2)
    print(f"saved {adapter_dir} after {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
