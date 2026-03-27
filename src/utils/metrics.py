"""
Metrics utilities for cybersecurity MCQ evaluation.

Provides accuracy, confusion matrix, classification report, and plotting helpers.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Guard matplotlib import – we don't want it to crash headless servers
try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


ANSWER_LABELS: List[str] = ["A", "B", "C", "D"]


# ── Core metrics ─────────────────────────────────────────────────────────────

def compute_accuracy(
    predictions: Sequence[str],
    references: Sequence[str],
) -> float:
    """Return fraction of matching elements (case-insensitive)."""
    if len(predictions) == 0:
        return 0.0
    correct = sum(
        1 for p, r in zip(predictions, references)
        if p.strip().upper() == r.strip().upper()
    )
    return correct / len(predictions)


def compute_confusion_matrix(
    predictions: Sequence[str],
    references: Sequence[str],
    labels: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Build a confusion matrix.

    Returns
    -------
    np.ndarray
        Shape ``(len(labels), len(labels))`` where ``cm[true][pred]`` is the count.
    """
    if labels is None:
        labels = ANSWER_LABELS
    label_to_idx = {l: i for i, l in enumerate(labels)}
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    for pred, ref in zip(predictions, references):
        p = pred.strip().upper()
        r = ref.strip().upper()
        ri = label_to_idx.get(r)
        pi = label_to_idx.get(p)
        if ri is not None and pi is not None:
            cm[ri][pi] += 1
    return cm


def compute_classification_report(
    predictions: Sequence[str],
    references: Sequence[str],
    labels: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Compute per-class precision, recall, and F1. Returns dict keyed by label.

    Also includes ``"macro_avg"`` and ``"weighted_avg"`` entries.
    """
    if labels is None:
        labels = ANSWER_LABELS
    cm = compute_confusion_matrix(predictions, references, labels)
    report: Dict[str, Dict[str, float]] = {}
    precisions, recalls, f1s, supports = [], [], [], []

    for i, label in enumerate(labels):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = cm[i, :].sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        report[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": int(support),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)

    total_support = sum(supports)
    weights = [s / total_support if total_support > 0 else 0 for s in supports]

    report["macro_avg"] = {
        "precision": round(np.mean(precisions), 4),
        "recall": round(np.mean(recalls), 4),
        "f1": round(np.mean(f1s), 4),
        "support": total_support,
    }
    report["weighted_avg"] = {
        "precision": round(sum(p * w for p, w in zip(precisions, weights)), 4),
        "recall": round(sum(r * w for r, w in zip(recalls, weights)), 4),
        "f1": round(sum(f * w for f, w in zip(f1s, weights)), 4),
        "support": total_support,
    }
    return report


def compute_prediction_distribution(
    predictions: Sequence[str],
    labels: Optional[List[str]] = None,
) -> Dict[str, int]:
    """Count how often each label (and 'invalid') was predicted."""
    if labels is None:
        labels = ANSWER_LABELS
    valid_set = set(l.upper() for l in labels)
    counter = Counter(p.strip().upper() if p.strip().upper() in valid_set else "INVALID"
                      for p in predictions)
    return dict(counter)


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray,
    labels: Optional[List[str]] = None,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
) -> None:
    """Plot and optionally save a confusion matrix heat-map."""
    if not _HAS_MPL:
        return
    if labels is None:
        labels = ANSWER_LABELS

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )

    # Print cell values
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_accuracy_comparison(
    dataset_names: List[str],
    accuracies: List[float],
    title: str = "Model Accuracy Comparison",
    save_path: Optional[str] = None,
) -> None:
    """Bar chart comparing accuracy across datasets."""
    if not _HAS_MPL:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2"]
    bars = ax.bar(dataset_names, accuracies, color=colors[:len(dataset_names)],
                  edgecolor="white", linewidth=0.8)

    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{acc:.2%}", ha="center", va="bottom", fontweight="bold")

    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.close(fig)
