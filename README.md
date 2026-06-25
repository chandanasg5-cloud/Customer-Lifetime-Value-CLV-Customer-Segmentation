# TRACE: Auditing Trajectory Signal in Early High-Value Customer Prediction

This repository accompanies the paper *TRACE: Auditing Trajectory Signal in Early
High-Value Customer Prediction* ([`paper/paper.pdf`](paper/paper.pdf)). It provides a
reference implementation of the TRACE (Trajectory-validated Recurrent-Attention
Customer Encoder) model and the Trajectory-Signal Validity (TSV) test, which is the
paper's principal methodological contribution.

## Overview

Customer lifetime value (CLV) models for identifying high-value customers are
typically evaluated on the full customer population. Such evaluations conflate two
distinct tasks: re-identifying customers who were already high-spend at enrollment,
and predicting customers whose behaviour will transition upward from a lower
baseline. A model can attain a high full-population AUC by performing the former
alone, while providing little of the trajectory signal that drives early
intervention.

The TSV-test addresses this by re-scoring each model on the restricted
subpopulation of mid-spend customers (those below the 75th spend percentile in the
feature window) and against a naive spend-threshold rule. A model passes when

    AUC_restricted >= 0.68    and    naive_F1 < 0.85 * model_F1.

TRACE pairs this audit with a transformer sequence encoder, self-supervised
contrastive pre-training over short (<= 90-day) transaction windows, and late fusion
of transaction and engagement signals, targeting the cold-start regime in which
aggregate RFM features are unstable.

## Repository structure

    paper/                 paper sources (IEEE format)
      paper.pdf            compiled PDF
      paper.tex            IEEEtran LaTeX source
      paper.md             Markdown source
      references.bib       bibliography
    src/trace/
      data.py              synthetic panel, RFM features, sequences, labels
      metrics.py           PR-AUC, ROC-AUC, lift@decile, precision@k
      baselines.py         numpy logistic regression; optional XGBoost / sklearn GBM
      tsv_test.py          the Trajectory-Signal Validity test
      models.py            TRACE transformer with InfoNCE contrastive objective
      train.py             contrastive pre-training and supervised fine-tuning
    scripts/
      run_demo.py          end-to-end demo on synthetic data
    requirements.txt
    LICENSE

The evaluation core (`data`, `metrics`, `baselines`, `tsv_test`) depends only on
NumPy and SciPy. The full TRACE model requires PyTorch; the XGBoost and
scikit-learn baselines are optional.

## Installation

    pip install -r requirements.txt

NumPy and SciPy are required. PyTorch is needed only for the TRACE model;
scikit-learn and XGBoost enable the stronger baselines.

## Usage

Run the end-to-end demo on synthetic data:

    python scripts/run_demo.py --n 4000

Use a 90-day cold-start feature window:

    python scripts/run_demo.py --n 4000 --coldstart

The demo generates a synthetic customer panel containing both a latent-wealth
confound and a genuine trajectory signal, trains the baselines (and TRACE when
PyTorch is available), and reports the metric bundle together with the TSV-test
verdict.

The components can also be used directly:

    from trace import data, baselines, metrics, tsv_test

    train = data.make_synthetic(n=4000, seed=0)
    test  = data.make_synthetic(n=4000, seed=1)

    X_tr, X_te = data.rfm_feature_matrix(train), data.rfm_feature_matrix(test)
    model = baselines.NumpyLogisticRegression().fit(X_tr, train.y)
    scores = model.predict_proba(X_te)

    print(metrics.summary(test.y, scores))
    print(tsv_test.run_tsv_test(test.y, scores,
                                test.feature_spend, test.mid_mask).as_dict())

`run_tsv_test` returns the full-population AUC, the restricted-population AUC and its
drop, the naive-rule and model F1 scores, and the pass/fail verdict. It can be
applied to any CLV model by passing the model's scores, the customers'
feature-window spend, and a mask for the mid-spend subpopulation.

## Data

`make_synthetic` reproduces the structure expected of a real transaction panel, such
as a public credit-card spend dataset: per-customer event sequences of the form
`[mcc, amount_bucket, day]`, engagement counts, RFM aggregates, a top-decile spend
label, and a strict feature/label temporal split that prevents leakage. To run on
real data, replace the generator with a loader that produces a `trace.data.Dataset`;
the models, metrics, and TSV-test are unchanged.

## Scope

This is a methodology and reference-implementation release. The empirical results in
the paper are stated as pre-registered design targets; the code reproduces the full
pipeline and the TSV-test on synthetic data. Evaluating on a real labelled panel is
the natural next step toward measured results.

## Citation

    @misc{gowda2026trace,
      title  = {TRACE: Auditing Trajectory Signal in Early High-Value Customer Prediction},
      author = {Gowda, Chandana S.},
      year   = {2026},
      note   = {https://github.com/chandanasg5-cloud/Customer-Lifetime-Value-CLV-Customer-Segmentation}
    }

## License

Released under the MIT License. See [`LICENSE`](LICENSE).
