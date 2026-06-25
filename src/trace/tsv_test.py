"""Trajectory-Signal Validity (TSV) test.

The central methodological contribution of TRACE. It separates a model that
detects *who is already high-spend* from one that detects *who is becoming
high-value*, by comparing:

  1. full-population AUC,
  2. restricted-population AUC on mid-spend customers (bottom 75% of
     feature-window spend), and
  3. a naive spend-threshold rule (flag customers whose feature-window spend
     is >= the 70th percentile).

Pass criteria (pre-registered):
    AUC_restricted >= 0.68  AND  naive_F1 < 0.85 * model_F1
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .metrics import roc_auc, best_f1, f1_at_threshold


@dataclass
class TSVResult:
    auc_full: float
    auc_restricted: float
    model_f1: float
    naive_f1: float
    auc_drop: float
    passed: bool

    def as_dict(self) -> dict:
        return asdict(self)


def naive_rule_scores(feature_spend: np.ndarray) -> np.ndarray:
    """Naive baseline: rank customers purely by feature-window spend."""
    return np.asarray(feature_spend, dtype=float)


def run_tsv_test(
    y_true: np.ndarray,
    model_scores: np.ndarray,
    feature_spend: np.ndarray,
    mid_mask: np.ndarray,
    auc_threshold: float = 0.68,
    naive_ratio: float = 0.85,
) -> TSVResult:
    """Run the TSV-test and return the pass/fail diagnosis."""
    y_true = np.asarray(y_true).astype(int)
    model_scores = np.asarray(model_scores, dtype=float)
    feature_spend = np.asarray(feature_spend, dtype=float)
    mid_mask = np.asarray(mid_mask).astype(bool)

    auc_full = roc_auc(y_true, model_scores)
    auc_restricted = roc_auc(y_true[mid_mask], model_scores[mid_mask])

    model_f1 = best_f1(y_true, model_scores)

    # naive rule: flag spend >= 70th percentile of feature spend
    thresh = np.quantile(feature_spend, 0.70)
    naive_pred = (feature_spend >= thresh).astype(float)
    naive_f1 = f1_at_threshold(y_true, naive_pred, threshold=0.5)

    passed = bool(
        (auc_restricted >= auc_threshold)
        and (naive_f1 < naive_ratio * model_f1)
    )
    return TSVResult(
        auc_full=auc_full,
        auc_restricted=auc_restricted,
        model_f1=model_f1,
        naive_f1=naive_f1,
        auc_drop=auc_full - auc_restricted,
        passed=passed,
    )
