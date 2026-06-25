"""Baseline models for high-value customer prediction.

``NumpyLogisticRegression`` is a dependency-free baseline (B1) so the repo
runs without scikit-learn. If scikit-learn / xgboost are installed, stronger
gradient-boosted baselines (B2/B3) are available via :func:`make_baseline`.
"""
from __future__ import annotations

import numpy as np


class NumpyLogisticRegression:
    """Class-weighted logistic regression trained with full-batch gradient descent."""

    def __init__(self, lr: float = 0.1, epochs: int = 400, l2: float = 1e-3,
                 class_weight: bool = True, seed: int = 0):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.class_weight = class_weight
        self.rng = np.random.default_rng(seed)
        self.w = None
        self.b = 0.0
        self.mu = None
        self.sd = None

    def _standardize(self, X, fit=False):
        if fit:
            self.mu = X.mean(axis=0)
            self.sd = X.std(axis=0) + 1e-8
        return (X - self.mu) / self.sd

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = self._standardize(np.asarray(X, dtype=float), fit=True)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0
        if self.class_weight:
            pos = max(y.sum(), 1.0)
            neg = max((1 - y).sum(), 1.0)
            sw = np.where(y == 1, neg / pos, 1.0)
        else:
            sw = np.ones(n)
        sw = sw / sw.mean()
        for _ in range(self.epochs):
            z = X @ self.w + self.b
            p = 1.0 / (1.0 + np.exp(-z))
            grad = (sw * (p - y))
            gw = X.T @ grad / n + self.l2 * self.w
            gb = grad.mean()
            self.w -= self.lr * gw
            self.b -= self.lr * gb
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = self._standardize(np.asarray(X, dtype=float))
        z = X @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-z))


def make_baseline(name: str = "logistic", **kwargs):
    """Factory: 'logistic' (numpy), 'xgboost', or 'gbm' (sklearn) if available."""
    name = name.lower()
    if name in ("logistic", "lr", "b1"):
        return NumpyLogisticRegression(**kwargs)
    if name in ("xgboost", "xgb", "b2"):
        try:
            from xgboost import XGBClassifier
        except ImportError as e:  # pragma: no cover
            raise ImportError("xgboost not installed; use name='logistic'") from e
        return _SklearnWrapper(XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
            scale_pos_weight=kwargs.get("scale_pos_weight", 9.0),
        ))
    if name in ("gbm", "sklearn", "b3"):
        try:
            from sklearn.ensemble import GradientBoostingClassifier
        except ImportError as e:  # pragma: no cover
            raise ImportError("scikit-learn not installed; use name='logistic'") from e
        return _SklearnWrapper(GradientBoostingClassifier())
    raise ValueError(f"unknown baseline: {name}")


class _SklearnWrapper:
    """Adapt sklearn/xgboost estimators to the ``.predict_proba -> (N,)`` API."""

    def __init__(self, est):
        self.est = est

    def fit(self, X, y):
        self.est.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.est.predict_proba(X)[:, 1]
