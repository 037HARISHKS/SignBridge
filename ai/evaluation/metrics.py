"""Classification metrics implemented with NumPy (no scikit-learn dependency)."""

from __future__ import annotations

from typing import Any

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def per_class_metrics(cm: np.ndarray) -> dict[str, np.ndarray]:
    tp = np.diag(cm).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    actual = cm.sum(axis=1).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(actual > 0, tp / actual, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": actual.astype(np.int64)}


def classification_report(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    """Accuracy, macro precision / recall / F1 (over classes present in y_true) and per-class rows."""
    n = len(labels)
    cm = confusion_matrix(y_true, y_pred, n)
    pc = per_class_metrics(cm)
    present = pc["support"] > 0
    total = int(cm.sum())
    return {
        "num_samples": total,
        "accuracy": float(np.trace(cm) / total) if total else 0.0,
        "macro_precision": float(pc["precision"][present].mean()) if present.any() else 0.0,
        "macro_recall": float(pc["recall"][present].mean()) if present.any() else 0.0,
        "macro_f1": float(pc["f1"][present].mean()) if present.any() else 0.0,
        "classes_evaluated": int(present.sum()),
        "per_class": [
            {"label": labels[i], "precision": float(pc["precision"][i]), "recall": float(pc["recall"][i]),
             "f1": float(pc["f1"][i]), "support": int(pc["support"][i])}
            for i in range(n)
        ],
        "confusion_matrix": cm.tolist(),
        "labels": labels,
    }


def selective_metrics(probs: np.ndarray, y_true: np.ndarray, thresholds: list[float],
                      background_index: int | None = None) -> list[dict[str, float]]:
    """Accuracy vs coverage when predictions below a confidence threshold are rejected
    (shown to the user as "unknown sign")."""
    rows = []
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    for th in thresholds:
        accepted = conf >= th
        if background_index is not None:
            accepted &= pred != background_index
            sign_mask = y_true != background_index
        else:
            sign_mask = np.ones_like(y_true, dtype=bool)
        n_acc = int(accepted.sum())
        correct = int((accepted & (pred == y_true)).sum())
        rows.append({
            "threshold": th,
            "coverage": float(n_acc / len(y_true)) if len(y_true) else 0.0,
            "selective_accuracy": float(correct / n_acc) if n_acc else 0.0,
            "sign_recall": float((accepted & (pred == y_true) & sign_mask).sum() / sign_mask.sum()) if sign_mask.any() else 0.0,
        })
    return rows


def recommend_threshold(rows: list[dict[str, float]], target_accuracy: float = 0.9, default: float = 0.7) -> float:
    """Lowest threshold whose selective accuracy reaches the target (max coverage)."""
    ok = [r for r in rows if r["selective_accuracy"] >= target_accuracy and r["coverage"] > 0]
    if not ok:
        return default
    return float(min(ok, key=lambda r: r["threshold"])["threshold"])
