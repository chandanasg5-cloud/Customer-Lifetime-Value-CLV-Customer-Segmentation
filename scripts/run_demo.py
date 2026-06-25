#!/usr/bin/env python3
"""End-to-end demo for TRACE on synthetic data.

Runs with numpy only (logistic baseline + TSV-test). If PyTorch / scikit-learn
are installed, additionally trains the full TRACE model and stronger baselines.

Usage:
    python scripts/run_demo.py
    python scripts/run_demo.py --coldstart --n 4000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from trace import data, metrics, baselines, tsv_test  # noqa: E402
from trace import models  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--coldstart", action="store_true",
                    help="use a 90-day cold-start feature window")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    train_ds = data.make_synthetic(n=args.n, seed=args.seed, coldstart=args.coldstart)
    test_ds = data.make_synthetic(n=args.n, seed=args.seed + 1, coldstart=args.coldstart)
    print(f"train n={len(train_ds)}  test n={len(test_ds)}  "
          f"positive_rate={test_ds.y.mean():.3f}  "
          f"mid-spend subset={test_ds.mid_mask.mean():.2f}")

    results: dict[str, dict] = {}

    # ---- B1: numpy logistic regression on RFM + engagement ----
    Xtr = data.rfm_feature_matrix(train_ds)
    Xte = data.rfm_feature_matrix(test_ds)
    b1 = baselines.NumpyLogisticRegression().fit(Xtr, train_ds.y)
    s1 = b1.predict_proba(Xte)
    results["B1_logistic_rfm"] = metrics.summary(test_ds.y, s1)
    tsv1 = tsv_test.run_tsv_test(test_ds.y, s1, test_ds.feature_spend, test_ds.mid_mask)
    results["B1_logistic_rfm"]["tsv"] = tsv1.as_dict()

    # ---- naive spend-threshold rule (adversarial comparator) ----
    naive = tsv_test.naive_rule_scores(test_ds.feature_spend)
    results["naive_spend_rule"] = metrics.summary(test_ds.y, naive)

    # ---- P2: full TRACE (only if PyTorch is available) ----
    if models.torch_available():
        from trace.train import train_trace
        print("PyTorch found - training TRACE...")
        _, score = train_trace(train_ds, pretrain_epochs=5, finetune_epochs=10,
                               seed=args.seed)
        st = score(test_ds)
        results["P2_TRACE"] = metrics.summary(test_ds.y, st)
        tsvt = tsv_test.run_tsv_test(test_ds.y, st, test_ds.feature_spend, test_ds.mid_mask)
        results["P2_TRACE"]["tsv"] = tsvt.as_dict()
    else:
        print("PyTorch not installed - skipping TRACE (run `pip install torch`).")

    print("\n=== Results ===")
    print(json.dumps(results, indent=2, default=float))

    print("\n=== TSV-test (B1 logistic) ===")
    print(f"  AUC full       : {tsv1.auc_full:.3f}")
    print(f"  AUC restricted : {tsv1.auc_restricted:.3f}  (drop {tsv1.auc_drop:.3f})")
    print(f"  model best-F1  : {tsv1.model_f1:.3f}")
    print(f"  naive rule F1  : {tsv1.naive_f1:.3f}")
    print(f"  PASS           : {tsv1.passed}")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2, default=float))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
