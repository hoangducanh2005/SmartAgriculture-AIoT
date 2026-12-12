"""Classification metrics as pure functions (no sklearn): confusion matrix, accuracy, P/R/F1, macro F1.

Zero-division convention: a precision/recall/F1 whose denominator is 0 is reported as 0.0.
"""

from __future__ import annotations

from typing import Any, Sequence


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> list[list[int]]:
    """``cm[t][p]`` = number of samples with true class ``t`` predicted as ``p``."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"length mismatch: {len(y_true)} vs {len(y_pred)}")
    cm = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(y_true, y_pred):
        cm[int(t)][int(p)] += 1
    return cm


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def classification_metrics(cm: list[list[int]], classes: Sequence[str]) -> dict[str, Any]:
    n = sum(map(sum, cm))
    per_class = {}
    for i, name in enumerate(classes):
        tp = cm[i][i]
        predicted = sum(row[i] for row in cm)
        support = sum(cm[i])
        precision, recall = _div(tp, predicted), _div(tp, support)
        per_class[name] = {"precision": precision, "recall": recall,
                           "f1": _div(2 * precision * recall, precision + recall), "support": support}
    k = len(classes)
    return {
        "n": n,
        "accuracy": _div(sum(cm[i][i] for i in range(k)), n),
        "macro_precision": sum(v["precision"] for v in per_class.values()) / k,
        "macro_recall": sum(v["recall"] for v in per_class.values()) / k,
        "macro_f1": sum(v["f1"] for v in per_class.values()) / k,
        "per_class": per_class,
        "confusion_matrix": cm,
    }
