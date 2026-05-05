# ─────────────────────────────────────────────────────────────
# utils/metrics.py
#
# Evaluation metrics and visualization helpers.
# ─────────────────────────────────────────────────────────────

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def compute_metrics(
    y_true: List[int],
    y_pred: List[int],
    num_classes: Optional[int] = None,
) -> Dict[str, float]:
    """
    Compute accuracy and macro-F1 score.

    WHY macro-F1?
    PlantVillage has imbalanced classes (some diseases are rare).
    Macro-F1 gives equal weight to all classes, so the model
    can't "cheat" by ignoring rare diseases.
    Micro-F1 would be dominated by frequent classes.

    Args:
        y_true:      list of ground truth class indices
        y_pred:      list of predicted class indices
        num_classes: total number of classes (for zero-division handling)

    Returns:
        dict with 'accuracy', 'f1', 'f1_macro', 'f1_weighted'
    """
    accuracy   = accuracy_score(y_true, y_pred)
    f1_macro   = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_micro   = f1_score(y_true, y_pred, average="micro",    zero_division=0)

    return {
        "accuracy":    round(accuracy,    4),
        "f1":          round(f1_macro,    4),   # primary metric
        "f1_macro":    round(f1_macro,    4),
        "f1_weighted": round(f1_weighted, 4),
        "f1_micro":    round(f1_micro,    4),
    }


def print_classification_report(
    y_true: List[int],
    y_pred: List[int],
    class_names: Optional[List[str]] = None,
):
    """Print per-class precision, recall, F1."""
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        zero_division=0,
    )
    print(report)


def plot_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    max_classes: int = 20,    # limit display for readability
):
    """
    Plot confusion matrix heatmap.

    Args:
        save_path: if provided, saves the figure to this path
        max_classes: only show the first N classes to keep the plot readable
    """
    cm = confusion_matrix(y_true, y_pred)

    # Limit to max_classes for readability
    n = min(len(cm), max_classes)
    cm = cm[:n, :n]
    labels = class_names[:n] if class_names else [str(i) for i in range(n)]

    # Normalize to percentages
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)

    fig, ax = plt.subplots(figsize=(max(10, n), max(8, n - 2)))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        vmin=0, vmax=1,
        linewidths=0.5,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Confusion Matrix (Normalized)", fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Metrics] Confusion matrix saved to {save_path}")

    plt.show()


def plot_training_curves(
    train_losses: List[float],
    val_accuracies: List[float],
    phase: int = 1,
    save_path: Optional[str] = None,
):
    """Plot loss and accuracy curves over epochs."""
    epochs = list(range(1, len(train_losses) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Loss curve
    ax1.plot(epochs, train_losses, "b-o", markersize=4, label="Train Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"Phase {phase} — Training Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy curve
    ax2.plot(epochs, val_accuracies, "g-o", markersize=4, label="Val Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title(f"Phase {phase} — Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Metrics] Training curves saved to {save_path}")

    plt.show()


def plot_scc_similarity_matrix(
    sim_matrix: List[List[float]],
    consensus_idx: int,
    save_path: Optional[str] = None,
):
    """
    Visualize the SCC cosine similarity matrix for one sample.

    This shows HOW the consensus was reached:
    - Bright diagonal cells = high self-similarity (expected = 1.0)
    - Off-diagonal brightness = agreement between paths
    - The row with highest mean = selected consensus path

    Args:
        sim_matrix:    K×K similarity matrix (from predictor debug output)
        consensus_idx: which row was selected as consensus
    """
    K = len(sim_matrix)
    matrix = np.array(sim_matrix)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="YlOrRd", vmin=0, vmax=1)

    # Annotate cells with values
    for i in range(K):
        for j in range(K):
            color = "white" if matrix[i, j] > 0.7 else "black"
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center",
                    fontsize=9, color=color)

    # Highlight the consensus row
    rect = plt.Rectangle(
        (-0.5, consensus_idx - 0.5), K, 1,
        fill=False, edgecolor="blue", linewidth=3
    )
    ax.add_patch(rect)

    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    ax.set_xticklabels([f"Path {i}" for i in range(K)])
    ax.set_yticklabels([
        f"Path {i} ← CONSENSUS" if i == consensus_idx else f"Path {i}"
        for i in range(K)
    ])
    ax.set_title("SCC Cosine Similarity Matrix\n(Blue = Selected Consensus Path)")
    plt.colorbar(im, ax=ax, label="Cosine Similarity")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
