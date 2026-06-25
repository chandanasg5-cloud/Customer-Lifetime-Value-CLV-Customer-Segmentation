"""Synthetic credit-card customer data + feature engineering (numpy-only).

The generator is designed so the trajectory-signal validity test (TSV-test)
is *meaningful*: each customer has

  * a latent baseline-wealth factor ``w`` that drives spend in BOTH the
    feature window and the label window (the "latent wealth" confound), and
  * a trajectory factor ``g`` that drives upward transition in the label
    window *beyond* what feature-window spend reveals.

A naive spend-threshold rule can exploit ``w`` (latent wealth). Only a model
that reads the behavioural *sequence* and engagement signals (which are
correlated with ``g``) can capture genuine trajectory signal, which is exactly
what the TSV-test is built to expose.

Real datasets (e.g. the American Express transaction panel) plug in through
:func:`build_dataset_from_frame`; the synthetic path lets the repo run
end-to-end with zero external data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_MCC = 12          # merchant-category-code vocabulary
FEATURE_DAYS = 180  # feature window length
COLDSTART_DAYS = 90
LABEL_DAYS = 90     # label window length
GAP_DAYS = 30       # gap between feature and label windows


@dataclass
class Dataset:
    """Container for one train/test split."""

    # transaction event sequences: list of (T, 3) arrays [mcc, amount_bucket, day]
    tx_seqs: list[np.ndarray]
    # engagement event counts per customer (app_open, offer_click, statement_view)
    eng_counts: np.ndarray          # (N, 3)
    rfm: np.ndarray                 # (N, 4) recency, frequency, monetary, tenure
    feature_spend: np.ndarray       # (N,) avg spend in feature window
    y: np.ndarray                   # (N,) binary high-value label
    mid_mask: np.ndarray            # (N,) True for bottom-75% feature-spend customers

    def __len__(self) -> int:
        return len(self.y)


def _amount_bucket(amount: float) -> int:
    return int(np.clip(np.log1p(max(amount, 0.0)) * 1.5, 0, 9))


def _simulate_customer(rng, w: float, g: float, feature_days: int):
    """Return (tx_seq, eng_counts, feature_avg_spend, label_total_spend)."""
    # Transaction frequency grows mildly with latent wealth.
    rate = 0.15 + 0.25 * _sig(w)
    n_feat = max(1, rng.poisson(rate * feature_days))
    days = np.sort(rng.integers(0, feature_days, size=n_feat))
    # Amount level driven by wealth; category mix drifts with trajectory g.
    base_amt = np.exp(2.5 + 0.9 * w + 0.15 * rng.standard_normal(n_feat))
    mcc = rng.integers(0, N_MCC, size=n_feat)
    # trajectory customers shift toward "premium" MCCs (0..3) late in the window
    premium = (mcc < 4).astype(float)
    drift = _sig(g) * (days / max(feature_days, 1))
    keep = rng.random(n_feat) < (0.5 + 0.4 * premium * drift)
    amounts = base_amt * (1.0 + 0.5 * premium * drift)
    tx = np.stack([
        mcc.astype(float),
        np.array([_amount_bucket(a) for a in amounts], dtype=float),
        days.astype(float),
    ], axis=1)[keep if keep.any() else slice(None)]

    feature_avg = float(amounts.mean())

    # Engagement: trajectory factor g strongly drives engagement intensity.
    eng = rng.poisson(
        np.array([2.0 + 6.0 * _sig(g), 0.5 + 3.0 * _sig(g), 1.0 + 2.0 * _sig(w)])
    ).astype(float)

    # Label-window spend: latent wealth + upward trajectory + noise.
    label_total = np.exp(
        3.0 + 0.9 * w + 1.1 * g + 0.30 * rng.standard_normal()
    )
    return tx, eng, feature_avg, float(label_total)


def _sig(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def make_synthetic(
    n: int = 4000,
    seed: int = 0,
    coldstart: bool = False,
) -> Dataset:
    """Generate a synthetic customer panel with latent-wealth + trajectory signal."""
    rng = np.random.default_rng(seed)
    feature_days = COLDSTART_DAYS if coldstart else FEATURE_DAYS

    w = rng.standard_normal(n)                       # latent wealth
    g = 0.4 * w + np.sqrt(1 - 0.4**2) * rng.standard_normal(n)  # trajectory (partly tied to w)

    tx_seqs, eng_list, feat_spend, label_spend = [], [], [], []
    for i in range(n):
        tx, eng, fa, lt = _simulate_customer(rng, w[i], g[i], feature_days)
        tx_seqs.append(tx)
        eng_list.append(eng)
        feat_spend.append(fa)
        label_spend.append(lt)

    eng_counts = np.array(eng_list)
    feature_spend = np.array(feat_spend)
    label_spend = np.array(label_spend)

    # RFM aggregates over the feature window
    recency = np.array([feature_days - s[:, 2].max() if len(s) else feature_days for s in tx_seqs])
    frequency = np.array([len(s) for s in tx_seqs], dtype=float)
    monetary = feature_spend
    tenure = np.full(n, float(feature_days))
    rfm = np.stack([recency, frequency, monetary, tenure], axis=1)

    # High-value label: top decile of label-window spend
    thresh = np.quantile(label_spend, 0.90)
    y = (label_spend >= thresh).astype(int)

    # Restricted (mid-spend) subset: bottom 75% of feature-window spend
    mid_mask = feature_spend < np.quantile(feature_spend, 0.75)

    return Dataset(tx_seqs, eng_counts, rfm, feature_spend, y, mid_mask)


def rfm_feature_matrix(ds: Dataset) -> np.ndarray:
    """Aggregate (RFM + engagement) feature matrix used by the baselines."""
    return np.concatenate([ds.rfm, ds.eng_counts], axis=1)


def pad_sequences(tx_seqs: list[np.ndarray], max_len: int = 64):
    """Pad/truncate variable-length transaction sequences to ``(N, max_len, 3)``.

    Returns (padded, mask) where mask is 1 for real events, 0 for padding.
    """
    n = len(tx_seqs)
    out = np.zeros((n, max_len, 3), dtype=np.float32)
    mask = np.zeros((n, max_len), dtype=np.float32)
    for i, s in enumerate(tx_seqs):
        t = min(len(s), max_len)
        if t:
            out[i, :t] = s[-t:]
            mask[i, :t] = 1.0
    return out, mask
