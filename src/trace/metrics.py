"""Evaluation metrics for high-value customer prediction (numpy-only).

All functions take ``y_true`` (0/1 array) and ``y_score`` (predicted
probabilities / scores). No scikit-learn dependency so the core evaluation
runs anywhere numpy is available.
"""
from __future__ import annotations

import numpy as np


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """ROC-AUC via the rank-statistic (Mann-Whitney U) formulation."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int(y_true.sum())
    n_neg = int((1 - y_true).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    start = cum - counts
    avg_rank_per_group = (start + cum + 1) / 2.0
    ranks = avg_rank_per_group[inv]
    sum_ranks_pos = ranks[y_true == 1].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the precision-recall curve (average precision)."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.sum() == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y = y_true[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / y_true.sum()
    # step integration over recall
    recall = np.concatenate([[0.0], recall])
    precision = np.concatenate([[1.0], precision])
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def f1_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> float:
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(y_score, dtype=float) >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return float(2 * prec * rec / (prec + rec))


def best_f1(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Max F1 over all score thresholds (operating-point-agnostic)."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    order = np.argsort(-y_score, kind="mergesort")
    y = y_true[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    fn = y_true.sum() - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return float(f1.max()) if len(f1) else 0.0


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    y_true = np.asarray(y_true).astype(int)
    k = min(k, len(y_true))
    if k == 0:
        return float("nan")
    top = np.argsort(-np.asarray(y_score, dtype=float), kind="mergesort")[:k]
    return float(y_true[top].mean())


def lift_at_decile(y_true: np.ndarray, y_score: np.ndarray, decile: float = 0.1) -> float:
    """Lift of the top ``decile`` fraction over the base positive rate."""
    y_true = np.asarray(y_true).astype(int)
    base = y_true.mean()
    if base == 0:
        return float("nan")
    k = max(1, int(round(decile * len(y_true))))
    return float(precision_at_k(y_true, y_score, k) / base)


def brier_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.clip(np.asarray(y_score, dtype=float), 0.0, 1.0)
    return float(np.mean((y_score - y_true) ** 2))


def summary(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Full metric bundle used throughout the experiments."""
    return {
        "roc_auc": roc_auc(y_true, y_score),
        "pr_auc": pr_auc(y_true, y_score),
        "best_f1": best_f1(y_true, y_score),
        "precision@100": precision_at_k(y_true, y_score, 100),
        "precision@500": precision_at_k(y_true, y_score, 500),
        "lift@decile": lift_at_decile(y_true, y_score),
        "brier": brier_score(y_true, y_score),
    }
