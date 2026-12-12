from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL_RESULTS = ROOT / "results" / "model_selection"
HP_RESULTS = ROOT / "results" / "hp_sweep"
QWEN_RESULTS = ROOT / "results" / "qwen_hp_sweep"
OUT = Path(__file__).resolve().parent

BLUE = "#3977E8"
TEAL = "#13A889"
ORANGE = "#F59E0B"
NAVY = "#17324D"
INK = "#203040"
MUTED = "#65758B"
BG = "#F7F9FC"


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_score(path):
    row = read_csv(path)[0]
    return {
        "accuracy": float(row["accuracy"]),
        "f1": float(row["f1_macro"]),
        "invalid": int(row["invalid"]),
        "n": int(row["n"]),
    }


def set_theme():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "axes.edgecolor": "#D7E0EA",
        }
    )


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor=BG)


def prompting_results():
    conditions = [
        ("Hungarian", "0-shot_hu_generate"),
        ("English", "0-shot_en_generate"),
        ("Swapped letters", "0-shot_hu_swapped_generate"),
        ("Hungarian\nlog-prob", "0-shot_hu_logprob"),
        ("Fixed 1-shot", "few-shot_hu_generate_left_first_fixed"),
    ]
    models = [
        ("Qwen2.5 0.5B", "qwen-0.5b-instruct", BLUE),
        ("Llama 3.2 3B", "llama-3b-instruct", TEAL),
    ]

    set_theme()
    fig, ax = plt.subplots(figsize=(12.8, 7.2), constrained_layout=True)
    fig.patch.set_facecolor(BG)
    x = np.arange(len(conditions))
    width = 0.36

    for model_index, (model_label, stem, color) in enumerate(models):
        accuracies = []
        f1s = []
        invalids = []
        for _, suffix in conditions:
            score = read_score(MODEL_RESULTS / f"{stem}_{suffix}_cv_scores.csv")
            accuracies.append(score["accuracy"])
            f1s.append(score["f1"])
            invalids.append(score["invalid"])

        positions = x + (-width / 2 if model_index == 0 else width / 2)
        bars = ax.bar(
            positions,
            accuracies,
            width=width,
            color=color,
            alpha=0.92,
            label=f"{model_label} accuracy",
            zorder=3,
        )
        for bar, accuracy, f1, invalid in zip(bars, accuracies, f1s, invalids):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.018,
                f"{accuracy:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=color,
                weight="bold",
            )
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.003,
                f"F1 {f1:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=INK,
            )
            if invalid:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    -0.055,
                    f"{invalid} invalid",
                    ha="center",
                    va="top",
                    fontsize=7,
                    color=MUTED,
                    rotation=25,
                )

    ax.set_xticks(x, [label.replace("Hungarian\nlog-prob", "Hungarian\nlog-prob") for label, _ in conditions])
    ax.set_ylim(0, 0.72)
    ax.set_yticks(np.arange(0, 0.71, 0.1))
    ax.set_ylabel("Accuracy")
    ax.set_title("Prompt wording and decoding shift baseline performance", loc="left", color=NAVY, weight="bold", fontsize=18, pad=24)
    ax.text(
        0,
        1.015,
        "Fold 0 · n=3,447 · labels: Left / Right · macro-F1 shown above bars",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=10,
    )
    ax.yaxis.grid(True, color="#DCE4ED", linewidth=0.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    fig.text(
        0.01,
        -0.015,
        "Corrected rerun; only Qwen2.5 and Llama 3.2 are shown.",
        color=MUTED,
        fontsize=9,
    )
    save(fig, "prompting_results")
    plt.close(fig)


def puli_finetuning_cv_test():
    fold_scores = [
        (0, 0.9237, 0.9172),
        (1, 0.9263, 0.9222),
        (2, 0.9216, 0.9166),
        (3, 0.9286, 0.9224),
        (4, 0.9289, 0.9240),
    ]
    test_accuracy = 0.9273772204806687
    test_f1 = 0.922481559774303

    set_theme()
    fig, ax = plt.subplots(figsize=(12.8, 7.0), constrained_layout=True)
    fig.patch.set_facecolor(BG)
    folds = [score[0] for score in fold_scores]
    accuracies = [score[1] for score in fold_scores]
    f1s = [score[2] for score in fold_scores]

    ax.plot(folds, accuracies, marker="o", markersize=9, linewidth=3, color=BLUE, label="Accuracy", zorder=3)
    ax.plot(folds, f1s, marker="o", markersize=9, linewidth=3, color=TEAL, label="Macro-F1", zorder=3)
    ax.axvline(4.55, linestyle=(0, (4, 4)), linewidth=1.2, color="#AAB8C8")

    for fold, accuracy, f1 in fold_scores:
        ax.text(fold, accuracy + 0.0028, f"{accuracy:.3f}", ha="center", va="bottom", color=BLUE, fontsize=9)
        ax.text(fold, f1 - 0.0035, f"{f1:.3f}", ha="center", va="top", color=TEAL, fontsize=9)

    ax.scatter([5], [test_accuracy], marker="*", s=180, color=BLUE, zorder=4)
    ax.scatter([5], [test_f1], marker="*", s=180, color=TEAL, zorder=4)
    ax.text(5, test_accuracy + 0.0028, f"{test_accuracy:.3f}", ha="center", va="bottom", color=BLUE, weight="bold", fontsize=9)
    ax.text(5, test_f1 - 0.0035, f"{test_f1:.3f}", ha="center", va="top", color=TEAL, weight="bold", fontsize=9)

    ax.set_xlim(-0.25, 5.25)
    ax.set_ylim(0.905, 0.940)
    ax.set_xticks(range(6), ["Fold 0\nn=3,447", "Fold 1\nn=3,446", "Fold 2\nn=3,446", "Fold 3\nn=3,446", "Fold 4\nn=3,446", "Held-out test\nn=1,914"])
    ax.set_yticks(np.arange(0.905, 0.941, 0.005))
    ax.set_ylabel("Score")
    ax.set_title("Puli LoRA stays consistent across folds and test", loc="left", color=NAVY, weight="bold", fontsize=18, pad=22)
    ax.text(
        0,
        1.015,
        "Selected setting: learning rate 1e-4 · LoRA rank 32",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=10,
    )
    ax.yaxis.grid(True, color="#DCE4ED", linewidth=0.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=9)
    ax.legend(frameon=False, loc="lower left", ncol=2)
    save(fig, "puli_finetuning_cv_test")
    plt.close(fig)


def finetuning_hp_sweeps():
    rows = [
        ("Puli-LlumiX 8B", "lr=5e-5, r16", 0.8294, 0.8381, BLUE),
        ("Puli-LlumiX 8B", "lr=1e-4, r16", 0.8672, 0.8702, BLUE),
        ("Puli-LlumiX 8B", "lr=2e-4, r16", 0.8699, 0.8699, BLUE),
        ("Puli-LlumiX 8B", "lr=1e-4, r32", 0.8671, 0.8760, BLUE),
        ("Qwen2.5 0.5B", "Baseline · 1 epoch", 0.8104, 0.8216, TEAL),
        ("Qwen2.5 0.5B", "Low LR · 1 epoch", 0.7450, 0.7627, TEAL),
        ("Qwen2.5 0.5B", "Rank 16 · 1 epoch", 0.8294, 0.8393, TEAL),
        ("Qwen2.5 0.5B", "3 epochs", 0.8482, 0.8584, TEAL),
        ("Qwen3 0.6B", "Baseline · 1 epoch", 0.8176, 0.8341, ORANGE),
        ("Qwen3 0.6B", "Low LR · 1 epoch", 0.7699, 0.7862, ORANGE),
        ("Qwen3 0.6B", "Rank 16 · 1 epoch", 0.8357, 0.8468, ORANGE),
        ("Qwen3 0.6B", "3 epochs", 0.8540, 0.8651, ORANGE),
    ]

    set_theme()
    fig, ax = plt.subplots(figsize=(13.2, 8.0), constrained_layout=True)
    fig.patch.set_facecolor(BG)
    y = np.arange(len(rows))[::-1]

    for index, (model, label, f1, accuracy, color) in enumerate(rows):
        yi = y[index]
        is_best = f1 == max(r[2] for r in rows if r[0] == model)
        if is_best:
            ax.hlines(yi, 0, f1, color=color, linewidth=7, zorder=2)
        ax.scatter(
            [f1],
            [yi],
            s=62 if is_best else 48,
            marker="*" if is_best else "o",
            color=color,
            zorder=3,
        )
        ax.text(
            f1 + 0.018,
            yi,
            f"F1 {f1:.2f} · Acc {accuracy:.2f}",
            va="center",
            ha="left",
            fontsize=9,
            color=INK,
            weight="bold" if is_best else "normal",
        )
        ax.text(
            -0.018,
            yi,
            label,
            va="center",
            ha="right",
            fontsize=9,
            color=INK,
        )
        if index == 0 or (index > 0 and rows[index - 1][0] != model):
            ax.text(
                -0.018,
                yi - 0.38,
                model,
                va="center",
                ha="right",
                fontsize=10,
                color=color,
                weight="bold",
            )

    ax.set_xlim(-0.0, 1.02)
    ax.set_xticks(np.arange(0, 1.01, 0.1))
    ax.set_xlabel("Macro-F1 on validation")
    ax.set_yticks([])
    ax.xaxis.grid(True, color="#DCE4ED", linewidth=0.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title("Best setting in each LoRA search", loc="center", color=NAVY, weight="bold", fontsize=19, pad=22)
    ax.text(
        0.5,
        1.015,
        "Each point is one configuration; stars mark the top macro-F1 within that model.",
        transform=ax.transAxes,
        ha="center",
        color=MUTED,
        fontsize=10,
    )
    save(fig, "finetuning_hp_sweeps")
    plt.close(fig)


if __name__ == "__main__":
    prompting_results()
    puli_finetuning_cv_test()
    finetuning_hp_sweeps()
