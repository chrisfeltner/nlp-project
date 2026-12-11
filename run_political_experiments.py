"""
Binary (Left/Right) classification experiments over k-fold CV data (full speeches).

Expects the CV pickle as: sets[0] -> {fold: {"training": [(text, label_id), ...],
"validation": [(text, label_id), ...]}}, label_id 0=Left, 1=Right.

Examples:
  python run_political_experiments.py --model_name qwen-0.5b-instruct --instruction_type 0-shot
  python run_political_experiments.py --model_name gemma-instruct --instruction_type few-shot --fewshot_source fixed
  python run_political_experiments.py --model_name qwen-0.5b-instruct --scoring logprob
  python run_political_experiments.py --model_name qwen-0.5b-instruct --do_sample --temperature 0.7 --top_p 0.9
"""

import argparse
import json
import os
import pickle
import random

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from utils.generate import Generation

ID_TO_LABEL = {0: "Left", 1: "Right"}

INSTRUCTIONS = {
    "hu": (
        "Az alábbi magyar parlamenti felszólalás alapján döntsd el, hogy a felszólaló "
        "pártja a baloldalhoz vagy a jobboldalhoz tartozik.\n"
        "Lehetőségek: (A) Baloldal, (B) Jobboldal.\n"
        "Csak a kategória betűjelével válaszolj (A vagy B)."
    ),
    "en": (
        "Based on the Hungarian parliamentary speech below, classify whether the speaker's "
        "party belongs to the political left or political right.\n"
        "Options: (A) Left, (B) Right.\n"
        "Respond only with the letter of the category (A or B)."
    ),
    "hu_swapped": (
        "Az alábbi magyar parlamenti felszólalás alapján döntsd el, hogy a felszólaló "
        "pártja a baloldalhoz vagy a jobboldalhoz tartozik.\n"
        "Lehetőségek: (A) Jobboldal, (B) Baloldal.\n"
        "Csak a kategória betűjelével válaszolj (A vagy B)."
    ),
}

# label_id (0=Left, 1=Right) -> which letter means that label, per variant.
# "hu" and "en" use the normal A=Left/B=Right mapping; "hu_swapped" reverses it.
LABEL_TO_LETTER_BY_VARIANT = {
    "hu": {0: "A", 1: "B"},
    "en": {0: "A", 1: "B"},
    "hu_swapped": {0: "B", 1: "A"},
}


# Hand-written, not sampled from the corpus
# LIMITATION: these are written in a generic, idealized style, not 
# the more procedural/interrupted register of real ParlaMint speeches
FIXED_FEWSHOT_EXAMPLES = {
    "left": [
        "Tisztelt Elnök Úr! A kormánynak kötelessége megvédeni a legkiszolgáltatottabb "
        "rétegeket: a minimálbér emelése, az ingyenes egészségügyi ellátás bővítése és a "
        "szociális lakhatási programok finanszírozása nem luxus, hanem alapvető állami "
        "felelősség.",
        "A munkavállalók jogainak erősítése és a szakszervezetek védelme elengedhetetlen "
        "ahhoz, hogy a gazdasági növekedés ne csak a tulajdonosokat, hanem a dolgozókat is "
        "gazdagítsa.",
    ],
    "right": [
        "Tisztelt Elnök Úr! A vállalkozások adóterheinek csökkentése és a bürokrácia "
        "leépítése teremti meg azt a környezetet, amelyben a magyar családok és "
        "vállalkozók önerőből boldogulhatnak, állami túlköltekezés nélkül.",
        "A hagyományos családmodell és a nemzeti szuverenitás védelme kell, hogy vezérelje "
        "törvényhozásunkat, nem pedig külső nyomásra hozott, átmeneti politikai divatok.",
    ],
}


def build_few_shot_instruction(base_instruction, training_pairs, k_per_class, seed, order="left_first",
                                label_to_letter=None, source="random"):
    label_to_letter = label_to_letter or {0: "A", 1: "B"}

    if source == "fixed":
        if k_per_class > len(FIXED_FEWSHOT_EXAMPLES["left"]):
            raise ValueError(f"Only {len(FIXED_FEWSHOT_EXAMPLES['left'])} fixed examples per class defined; "
                              f"add more to FIXED_FEWSHOT_EXAMPLES or lower --num_examples_per_class")
        left_ex = FIXED_FEWSHOT_EXAMPLES["left"][:k_per_class]
        right_ex = FIXED_FEWSHOT_EXAMPLES["right"][:k_per_class]
    else:
        rng = random.Random(seed)
        left_texts = [t for t, l in training_pairs if l == 0]
        right_texts = [t for t, l in training_pairs if l == 1]
        left_ex = rng.sample(left_texts, k_per_class)
        right_ex = rng.sample(right_texts, k_per_class)

    pairs = []
    for i in range(k_per_class):
        l_str = f"Input: {left_ex[i]}\nAnswer: {label_to_letter[0]}\n"
        r_str = f"Input: {right_ex[i]}\nAnswer: {label_to_letter[1]}\n"
        if order == "left_first":
            pairs.extend([l_str, r_str])
        else:
            pairs.extend([r_str, l_str])
    return base_instruction + "\n\nPéldák:\n" + "".join(pairs)


def parse_letter(generated_string, letter_to_label):
    clean = generated_string.strip().upper()
    if clean.startswith("A") or "(A)" in clean:
        return letter_to_label["A"]
    elif clean.startswith("B") or "(B)" in clean:
        return letter_to_label["B"]
    return -1


def load_test_pairs(path, label_col="Party_orientation", text_col="sentence"):
    """
    Loads a held-out test set, independent of the CV folds.

    """
    with open(path, "rb") as f:
        obj = pickle.load(f)

    if hasattr(obj, "columns"):
        label_to_id = {"Left": 0, "Right": 1}
        texts = obj[text_col].tolist()
        labels = [label_to_id[l] if isinstance(l, str) else l for l in obj[label_col].tolist()]
        return list(zip(texts, labels))
    else:  # already a list of (text, label) pairs
        return list(obj)


def find_token_id(tokenizer, letter):
    for cand in (letter, f" {letter}"):
        ids = tokenizer.encode(cand, add_special_tokens=False)
        if len(ids) == 1:
            return ids[0]


def run_generate(gen, texts, instruction, batch_size, do_sample, temperature, top_p, seed, letter_to_label):
    preds, invalid = [], 0
    for i in tqdm(range(0, len(texts), batch_size), desc="generate"):
        batch = texts[i : i + batch_size]
        if do_sample:
            _, outs = gen.generate_samples_batch(batch, instruction, temperature=temperature, top_p=top_p, seed=seed)
        else:
            _, outs = gen.generate_greedy_batch(batch, instruction)
        for out in outs:
            p = parse_letter(out, letter_to_label)
            if p == -1:
                invalid += 1
            preds.append(p)
    return preds, invalid


def run_logprob(gen, texts, instruction, batch_size, letter_to_label):
    a_id = find_token_id(gen.tokenizer, "A")
    b_id = find_token_id(gen.tokenizer, "B")
    preds = []
    for i in tqdm(range(0, len(texts), batch_size), desc="logprob"):
        batch = texts[i : i + batch_size]
        input_ids, attention_mask = gen._batch_inputs(batch, instruction)
        with torch.inference_mode():
            # logits_to_keep=1: only the last position is needed; full logits are batch x seq x vocab
            # (128k vocab for Llama 3), which runs out of memory on long speeches with an 8B model
            logits = gen.model(input_ids, attention_mask=attention_mask, logits_to_keep=1).logits[:, -1, :]
        for j in range(len(batch)):
            preds.append(letter_to_label["A"] if logits[j, a_id] > logits[j, b_id] else letter_to_label["B"])
    return preds, 0  # never invalid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=None, help="Run a single fold; omit to run all folds")
    ap.add_argument("--instruction_type", type=str, default="0-shot", choices=["0-shot", "few-shot"])
    ap.add_argument("--instruction_variant", type=str, default="hu", choices=["hu", "en", "hu_swapped"])
    ap.add_argument("--fewshot_order", type=str, default="left_first", choices=["left_first", "right_first"])
    ap.add_argument("--fewshot_source", type=str, default="random", choices=["random", "fixed"],
                     help="'random' samples from training data each run; 'fixed' uses the hand-picked "
                          "examples in FIXED_FEWSHOT_EXAMPLES, identical across every run/model.")
    ap.add_argument("--scoring", type=str, default="generate", choices=["generate", "logprob"])
    ap.add_argument("--do_sample", action="store_true", help="Only used when --scoring generate")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--model_name", type=str, default="qwen-0.5b-instruct")
    ap.add_argument("--input_path", type=str, default="./project3_data/cross_validation_sets.pkl")
    ap.add_argument("--test_path", type=str, default=None,
                     help="If set, evaluate ONCE on this held-out test set instead of looping over CV folds. "
                          "Use only for the final before/after comparison -- never for model selection.")
    ap.add_argument("--output_path", type=str, default="./results/project3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adapter_path", type=str, default=None)
    ap.add_argument("--adapter_fold", type=int, default=0,
                     help="Which fold's adapter to use in --test_path mode. ")
    ap.add_argument("--num_examples_per_class", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    random.seed(args.seed)
    os.makedirs(args.output_path, exist_ok=True)

    if args.test_path is not None:
        # Final test-set mode: one pass, no CV folds, no fold-specific adapter switching.
        test_pairs = load_test_pairs(args.test_path)
        folds = {"test": {"training": [], "validation": test_pairs}}
        fold_ids = ["test"]
    else:
        with open(args.input_path, "rb") as f:
            sets = pickle.load(f)
        folds = sets[0]
        fold_ids = [args.fold] if args.fold is not None else list(folds.keys())

    if "ft-lora" in args.model_name and args.adapter_path is None:
        raise ValueError("--adapter_path is required for a *-ft-lora model_name")

    # Random demonstrations need training data, which doesn't exist in --test_path mode.
    # Fixed demonstrations don't depend on training data at all, so they're fine either way.
    if args.test_path is not None and args.instruction_type == "few-shot" and args.fewshot_source == "random":
        raise ValueError(
            "few-shot with --fewshot_source random needs training data, which isn't available "
            "in --test_path mode. Use --fewshot_source fixed instead, or --instruction_type 0-shot."
        )

    gen = None
    rows = []
    for fold in fold_ids:
        data = folds[fold]
        texts = [t for t, _ in data["validation"]]
        gold = [l for _, l in data["validation"]]

        if "ft-lora" in args.model_name:
            # One adapter per fold. In --test_path mode fold is always "test", so
            # --adapter_fold picks which trained fold's adapter to apply instead.
            adapter_fold = fold if args.test_path is None else args.adapter_fold
            if gen is not None:
                del gen.model, gen.tokenizer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            gen = Generation(args.model_name, device=args.device, adapter_path=f"{args.adapter_path}/fold-{adapter_fold}/lora-adapter")
        elif gen is None:
            gen = Generation(args.model_name, device=args.device)

        base_instruction = INSTRUCTIONS[args.instruction_variant]
        letter_to_label = {v: k for k, v in LABEL_TO_LETTER_BY_VARIANT[args.instruction_variant].items()}

        if args.instruction_type == "few-shot":
            instruction = build_few_shot_instruction(
                base_instruction, data["training"], args.num_examples_per_class,
                seed=args.seed, order=args.fewshot_order,
                label_to_letter=LABEL_TO_LETTER_BY_VARIANT[args.instruction_variant],
                source=args.fewshot_source,
            )
        else:
            instruction = base_instruction

        if args.scoring == "logprob":
            preds, invalid = run_logprob(gen, texts, instruction, args.batch_size, letter_to_label)
        else:
            preds, invalid = run_generate(gen, texts, instruction, args.batch_size, args.do_sample, args.temperature, args.top_p, args.seed, letter_to_label)

        valid = [(p, g) for p, g in zip(preds, gold) if p != -1]
        if valid:
            vp, vg = zip(*valid)
            acc = accuracy_score(vg, vp)
            f1 = f1_score(vg, vp, average="macro")
        else:
            acc, f1 = float("nan"), float("nan")

        print(f"[fold {fold}] acc={acc:.4f} f1={f1:.4f} invalid={invalid}/{len(texts)}")
        rows.append({
            "fold": fold, "accuracy": acc, "f1_macro": f1,
            "invalid": invalid, "n": len(texts),
        })

        # save raw predictions for this fold too, in case we want to inspect them later
        tag = f"{args.model_name}_{args.instruction_type}_{args.instruction_variant}_{args.scoring}"
        if args.instruction_type == "few-shot":
            tag += f"_{args.fewshot_order}_{args.fewshot_source}"
        out_name = f"{tag}_fold{fold}.json"
        with open(os.path.join(args.output_path, out_name), "w") as f:
            json.dump(
                [{"text": t, "gold": ID_TO_LABEL[g], "pred": ID_TO_LABEL.get(p, "INVALID")}
                 for t, g, p in zip(texts, gold, preds)],
                f, indent=2, ensure_ascii=False,
            )

    summary_name = f"{tag}_cv_scores.csv"
    pd.DataFrame(rows).to_csv(os.path.join(args.output_path, summary_name), index=False)
    print(f"Saved {os.path.join(args.output_path, summary_name)}")


if __name__ == "__main__":
    main()