"""Evaluation metrics (numpy only, no sklearn needed at serving time)."""

from __future__ import annotations

from typing import Any

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def energy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Energy score (Liu et al., 2020): higher = more out-of-distribution."""
    z = logits / temperature
    m = z.max(axis=1)
    return -(m + np.log(np.exp(z - m[:, None]).sum(axis=1))) * temperature


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def classification_report(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    n = len(labels)
    cm = confusion_matrix(y_true, y_pred, n)
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros(n), where=cm.sum(axis=0) > 0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros(n), where=cm.sum(axis=1) > 0)
    f1 = np.divide(
        2 * precision * recall, precision + recall, out=np.zeros(n), where=(precision + recall) > 0
    )
    present = cm.sum(axis=1) > 0
    return {
        "accuracy": float(tp.sum() / max(1, cm.sum())),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "per_class": {
            labels[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(cm[i].sum()),
            }
            for i in range(n)
        },
        "confusion_matrix": cm.tolist(),
    }


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, bins: int = 15) -> float:
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Temperature scaling: pick T minimising NLL on a held-out set (grid search, dependency-free)."""
    best_t, best_nll = 1.0, np.inf
    for t in np.concatenate([np.linspace(0.3, 1.0, 15), np.linspace(1.05, 5.0, 80)]):
        p = softmax(logits, t)
        nll = -np.log(p[np.arange(len(y_true)), y_true] + 1e-12).mean()
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


# ---------------------------------------------------------------- multi-label head (one sigmoid per class)
# A photo can show two diseases at once (e.g. miner + rust). The ``multilabel`` head scores each class on its
# own; ``head`` in model_meta.json says which formulas apply. "softmax" is the original single-label head.


def sigmoid(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits / temperature, -50, 50)))


def joint_energy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Joint energy (Wang et al., 2021), the multi-label energy score: higher = more out-of-distribution."""
    z = logits / temperature
    return -np.logaddexp(0.0, z).sum(axis=1) * temperature


def probabilities(logits: np.ndarray, temperature: float, head: str = "softmax") -> np.ndarray:
    return sigmoid(logits, temperature) if head == "multilabel" else softmax(logits, temperature)


def ood_score(logits: np.ndarray, temperature: float, head: str = "softmax") -> np.ndarray:
    return joint_energy(logits, temperature) if head == "multilabel" else energy(logits, temperature)


def multi_hot(labels_all: list[str], labels: list[str]) -> np.ndarray:
    """``"miner+rust"`` style strings -> (n, n_labels) 0/1 matrix."""
    out = np.zeros((len(labels_all), len(labels)), dtype=np.float32)
    for i, s in enumerate(labels_all):
        for lbl in str(s).split("+"):
            if lbl in labels:
                out[i, labels.index(lbl)] = 1.0
    return out


def fit_temperature_sigmoid(logits: np.ndarray, targets: np.ndarray) -> float:
    """Temperature scaling for sigmoid outputs: T minimising binary cross-entropy on a held-out set."""
    best_t, best_nll = 1.0, np.inf
    for t in np.concatenate([np.linspace(0.3, 1.0, 15), np.linspace(1.05, 5.0, 80)]):
        p = np.clip(sigmoid(logits, t), 1e-7, 1 - 1e-7)
        nll = -(targets * np.log(p) + (1 - targets) * np.log(1 - p)).mean()
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


def multilabel_report(probs: np.ndarray, targets: np.ndarray, labels: list[str], thr: float = 0.5) -> dict:
    """Per-photo multi-label quality: is every disease present found (p >= thr), and nothing else?"""
    pred = probs >= thr
    true = targets >= 0.5
    multi = true.sum(axis=1) >= 2
    tp, fp, fn = (pred & true).sum(0), (pred & ~true).sum(0), (~pred & true).sum(0)
    f1 = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
    return {
        "exact_match": float((pred == true).all(axis=1).mean()),
        "n_multi": int(multi.sum()),
        "multi_all_found": float((pred[multi] | ~true[multi]).all(axis=1).mean()) if multi.any() else None,
        "f1_per_label": {lbl: float(f) for lbl, f in zip(labels, f1, strict=True)},
    }
