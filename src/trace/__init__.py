"""TRACE: Trajectory-validated Recurrent-Attention Customer Encoder.

A reference implementation of the methodology in
"TRACE: Auditing Trajectory Signal in Early High-Value Customer Prediction".

Public API
----------
- data:        synthetic panel generation + feature engineering
- metrics:     numpy-only evaluation metrics (PR-AUC, lift@decile, ...)
- baselines:   logistic / gradient-boosted baselines
- tsv_test:    the Trajectory-Signal Validity test (paper's core contribution)
- models:      the TRACE transformer encoder + contrastive pre-training (PyTorch)
- train:       training / evaluation orchestration
"""
from . import baselines, data, metrics, tsv_test

__all__ = ["data", "metrics", "baselines", "tsv_test"]
__version__ = "0.1.0"
