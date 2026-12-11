"""
Generate paper-style figures and comparison summary tables for:
Richard et al. (2023), "Emotion Recognition Model using Product Review
from Indonesia Marketplace" (COSITE 2023, IEEE).

Figures generated:
  1. results/fig2_data_distribution.png     (replicates Fig. 2)
  2. results/fig3_training_validation.png   (replicates Fig. 3)
  3. results/fig5_confusion_matrix.png      (replicates Fig. 5)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from preprocessing import LABEL_LIST


def plot_data_distribution(csv_path: Path, out_path: Path) -> None:
    df = pd.read_csv(csv_path)
    order = ["Anger", "Fear", "Happy", "Love", "Sadness"]
    counts = [int((df["Emotion"] == emo).sum()) for emo in order]

    plt.figure(figsize=(8, 4.8))
    bars = plt.bar(order, counts, width=0.52, color="#7b83eb", edgecolor="#3f47a6")
    for bar, cnt in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 25,
            f"{cnt:,}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    plt.title("Data Distribution of PRDECT-ID (Replicating Fig. 2)", fontsize=12, fontweight="bold")
    plt.xlabel("Emotion Class")
    plt.ylabel("Number (#) of Product Reviews")
    plt.ylim(0, max(counts) * 1.15)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_training_curve(indobert_res: dict, out_path: Path) -> None:
    hist = indobert_res["history"]
    epochs = [f"Epoch {h['epoch']}" for h in hist]
    train_acc = [h["train_accuracy"] for h in hist]
    val_acc = [h["val_accuracy"] for h in hist]
    train_f1 = [h["train_f1_macro"] for h in hist]
    val_f1 = [h["val_f1_macro"] for h in hist]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: Accuracy (matches Fig. 3 in paper)
    axes[0].plot(epochs, train_acc, marker="o", linewidth=2.2, label="Train Accuracy")
    axes[0].plot(epochs, val_acc, marker="o", linewidth=2.2, label="Valid Accuracy")
    for i, (ta, va) in enumerate(zip(train_acc, val_acc)):
        axes[0].annotate(f"{ta:.2f}", (i, ta), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=9)
        axes[0].annotate(f"{va:.2f}", (i, va), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    axes[0].set_title("Training and Validation Accuracy (Fig. 3 Style)")
    axes[0].set_ylim(0.0, 0.9)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    axes[0].legend()

    # Right: Macro F1-Score (matches Table V + Validation curve)
    axes[1].plot(epochs, train_f1, marker="s", linewidth=2.2, label="Train F1-Score")
    axes[1].plot(epochs, val_f1, marker="s", linewidth=2.2, label="Valid F1-Score")
    for i, (tf, vf) in enumerate(zip(train_f1, val_f1)):
        axes[1].annotate(f"{tf:.2f}", (i, tf), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=9)
        axes[1].annotate(f"{vf:.2f}", (i, vf), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    axes[1].set_title("Training and Validation Macro F1-Score")
    axes[1].set_ylim(0.0, 0.9)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.suptitle("IndoBERT-base-p1 (lr=3e-6, bs=32, epochs=4)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_confusion_matrix(indobert_res: dict, out_path: Path, split_key: str = "best_test") -> None:
    cm = np.array(indobert_res[split_key]["confusion_matrix"])
    display_labels = ["sadness", "anger", "love", "fear", "happiness"]

    plt.figure(figsize=(6.8, 5.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=display_labels,
        yticklabels=display_labels,
        cbar=True,
        annot_kws={"size": 11},
    )
    f1_val = indobert_res[split_key]["f1_macro"]
    plt.title(f"Confusion Matrix — Replicated IndoBERT (F1 = {f1_val:.2%})", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    results_dir = root / "results"
    indobert_path = results_dir / "indobert_replication.json"
    tfidf_path = results_dir / "tfidf_results.json"

    plot_data_distribution(root / "PRDECT-ID Dataset.csv", results_dir / "fig2_data_distribution.png")

    if indobert_path.exists():
        indobert_res = json.loads(indobert_path.read_text(encoding="utf-8"))
        plot_training_curve(indobert_res, results_dir / "fig3_training_validation.png")
        plot_confusion_matrix(indobert_res, results_dir / "fig5_confusion_matrix.png", split_key="best_test")
        print("Saved plots to results/: fig2_data_distribution.png, fig3_training_validation.png, fig5_confusion_matrix.png")

        # Print comparison table vs Paper Table VI
        paper_t6 = {
            "Sadness": (0.58, 0.78, 0.66),
            "Anger": (0.65, 0.61, 0.63),
            "Love": (0.84, 0.83, 0.83),
            "Fear": (0.63, 0.58, 0.60),
            "Happy": (0.81, 0.81, 0.81),
        }
        rep = indobert_res["best_test"]["classification_report"]
        print("\n=== Comparison vs Paper Table VI (Test Set) ===")
        print(f"{'Class':10s} | {'Paper P/R/F1':18s} | {'Replica P/R/F1':18s}")
        print("-" * 54)
        for cls in LABEL_LIST:
            pp, pr, pf = paper_t6[cls]
            rp = rep[cls]["precision"]
            rr = rep[cls]["recall"]
            rf = rep[cls]["f1-score"]
            print(f"{cls:10s} | {pp:.2f} / {pr:.2f} / {pf:.2f}   | {rp:.2f} / {rr:.2f} / {rf:.2f}")
        print("-" * 54)
        print(
            f"{'Macro Avg':10s} | 0.70 / 0.72 / 0.71   | "
            f"{indobert_res['best_test']['precision_macro']:.2f} / "
            f"{indobert_res['best_test']['recall_macro']:.2f} / "
            f"{indobert_res['best_test']['f1_macro']:.2f}"
        )

    if tfidf_path.exists():
        tfidf_res = json.loads(tfidf_path.read_text(encoding="utf-8"))
        print("\n=== TF-IDF Baseline Summary ===")
        for clf_name, res in tfidf_res.items():
            print(f"  {clf_name:20s}: {res['best_config']}")


if __name__ == "__main__":
    main()
