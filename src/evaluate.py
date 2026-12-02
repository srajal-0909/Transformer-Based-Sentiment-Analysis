import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import FIGURES_DIR, ID2LABEL, REPORTS_DIR


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: list[str] | None = None,
) -> dict:
    """Compute overall macro/weighted metrics, per-class metrics, and confusion matrix."""
    if label_names is None:
        label_names = [ID2LABEL[i] for i in sorted(ID2LABEL.keys())]

    labels = list(range(len(label_names)))
    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class = {}
    for idx, name in enumerate(label_names):
        per_class[name] = {
            "precision": round(float(per_p[idx]), 4),
            "recall": round(float(per_r[idx]), 4),
            "f1": round(float(per_f1[idx]), 4),
            "support": int(per_sup[idx]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, target_names=label_names, digits=4, zero_division=0
        ),
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    label_names: list[str],
    title: str = "Test Set Confusion Matrix",
    out_path: Path = FIGURES_DIR / "confusion_matrix.png",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm, dtype=float)
    row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm_arr / row_sums

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))

    sns.heatmap(
        cm_arr.astype(int),
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=label_names,
        yticklabels=label_names,
        ax=axes[0],
    )
    axes[0].set_title(f"{title} (Counts)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        cbar=False,
        xticklabels=label_names,
        yticklabels=label_names,
        ax=axes[1],
    )
    axes[1].set_title(f"{title} (Row-Normalized)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_training_history(
    history: list[dict],
    out_path: Path = FIGURES_DIR / "training_history.png",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].plot(df["epoch"], df["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(df["epoch"], df["val_loss"], marker="s", label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].legend(frameon=True)
    axes[0].grid(alpha=0.25)

    axes[1].plot(df["epoch"], df["val_macro_f1"], marker="o", color="#2c5f8a", label="Val Macro F1")
    axes[1].plot(df["epoch"], df["val_accuracy"], marker="s", color="#4f9d69", label="Val Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation Metrics by Epoch")
    axes[1].legend(frameon=True)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    out_path: Path = FIGURES_DIR / "model_comparison.png",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = ["macro_precision", "macro_recall", "macro_f1", "accuracy"]
    labels = ["Macro Precision", "Macro Recall", "Macro F1", "Accuracy"]

    x = np.arange(len(comparison_df))
    width = 0.18

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    for i, (m, lbl) in enumerate(zip(metrics, labels)):
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, comparison_df[m], width=width, label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(comparison_df["model"], fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Test Set Comparison Across Text Representations")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_misclassified_examples(
    texts: list[str],
    y_true: np.ndarray,
    probs: np.ndarray,
    out_path: Path = REPORTS_DIR / "misclassified_examples.csv",
    top_n: int = 50,
) -> pd.DataFrame:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    y_pred = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)

    rows = []
    for idx, (text, yt, yp, c) in enumerate(zip(texts, y_true, y_pred, conf)):
        if yt != yp:
            rows.append(
                {
                    "index": idx,
                    "actual_label": ID2LABEL[int(yt)],
                    "predicted_label": ID2LABEL[int(yp)],
                    "confidence": round(float(c), 4),
                    "text": text,
                }
            )

    err_df = (
        pd.DataFrame(rows)
        .sort_values("confidence", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    err_df.to_csv(out_path, index=False)
    return err_df


def save_metrics_bundle(
    comparison_df: pd.DataFrame,
    bert_metrics: dict,
    token_stats: dict,
    history: list[dict],
    reports_dir: Path = REPORTS_DIR,
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    pd.DataFrame(history).to_csv(reports_dir / "training_history.csv", index=False)

    summary = {
        "tokenization_stats": token_stats,
        "bert_test_metrics": {k: v for k, v in bert_metrics.items() if k != "classification_report"},
    }
    with open(reports_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
