"""Classification metrics and confusion matrix plotting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from absa_electra.types import ID2LABEL


def compute_metrics(eval_pred: Any) -> dict[str, float]:
    """Compute accuracy, weighted/macro precision/recall/F1, and per-class F1."""
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    predictions, labels = eval_pred
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    preds = np.argmax(predictions, axis=1)

    label_ids = [0, 1, 2]
    accuracy = float(accuracy_score(labels, preds))
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        labels, preds, labels=label_ids, average="weighted", zero_division=0
    )
    precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(
        labels, preds, labels=label_ids, average="macro", zero_division=0
    )
    _, _, f1_per_class, _ = precision_recall_fscore_support(
        labels, preds, labels=label_ids, average=None, zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision": float(precision_w),
        "recall": float(recall_w),
        "f1": float(f1_w),
        "macro_precision": float(precision_m),
        "macro_recall": float(recall_m),
        "macro_f1": float(f1_m),
        "positive_f1": float(f1_per_class[0]),
        "negative_f1": float(f1_per_class[1]),
        "neutral_f1": float(f1_per_class[2]),
    }


def save_confusion_matrix_plot(
    true_labels: Any,
    predicted_labels: Any,
    output_path: Path,
) -> Path:
    """Render and save a confusion matrix heatmap PNG."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    label_names = [ID2LABEL[i] for i in (0, 1, 2)]
    cm = confusion_matrix(true_labels, predicted_labels, labels=[0, 1, 2])

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
        annot_kws={"size": 16},
    )
    plt.title("Confusion Matrix", fontsize=18)
    plt.xlabel("Predicted Label", fontsize=14)
    plt.ylabel("True Label", fontsize=14)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    return output_path
