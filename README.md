# TRACE — Customer Lifetime Value (CLV) & Customer Segmentation

**Auditing trajectory signal in early high-value credit-card customer prediction.**

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Eval core](https://img.shields.io/badge/eval%20core-NumPy%20only-orange)
![Full model](https://img.shields.io/badge/full%20model-PyTorch-ee4c2c)
![Status](https://img.shields.io/badge/status-methodology%20%2B%20reference%20impl-lightgrey)

📄 **Paper:** [`paper/paper.pdf`](paper/paper.pdf) · 🧪 **Quickstart:** [`scripts/run_demo.py`](scripts/run_demo.py) · 🔬 **Core test:** [`src/trace/tsv_test.py`](src/trace/tsv_test.py)

This repository accompanies the paper *"TRACE: Auditing Trajectory Signal in Early
High-Value Customer Prediction"* (see [`paper/paper.pdf`](paper/paper.pdf)). It
provides a clean, runnable reference implementation of **TRACE**
(*Trajectory-validated Recurrent-Attention Customer Encoder*) and, most importantly,
the **Trajectory-Signal Validity (TSV) test** — the paper's central methodological
contribution.

---

## The core idea

Standard CLV / high-value-customer models report strong AUCs, but almost always on
*full-population* evaluations. That conflates two very different tasks:

1. **Latent-wealth detection** — re-identifying customers who were *already*
   high-spend at enrollment.
2. **Trajectory prediction** — identifying customers who will *transition upward*
   from a lower baseline.

A model can score a high full-population AUC purely by doing (1), while being useless
at (2) — the task that actually drives early intervention value. **The TSV-test
exposes this** by re-scoring every model on the *restricted* subpopulation of
mid-spend customers and against a naive spend-threshold rule.

> **Pass criteria (pre-registered):** `AUC_restricted ≥ 0.68` **and**
> `naive_F1 < 0.85 × model_F1`.

TRACE pairs this audit with a transformer sequence encoder, self-supervised
**contrastive pre-training** over short (≤90-day) transaction windows, and **late
fusion** of transaction and engagement signals — designed to win precisely in the
cold-start regime where aggregate RFM features are unstable.

---

## Repository layout

```
.
├── paper/                     # the paper (IEEE format)
│   ├── paper.pdf              # compiled PDF
│   ├── paper.tex              # IEEEtran LaTeX source
│   ├── paper.md               # Markdown source
│   └── references.bib
├── src/trace/
│   ├── data.py                # synthetic panel + RFM + sequences + labels (numpy)
│   ├── metrics.py             # PR-AUC, ROC-AUC, lift@decile, precision@k (numpy)
│   ├── baselines.py           # logistic (numpy) + optional XGBoost / sklearn GBM
│   ├── tsv_test.py            # the Trajectory-Signal Validity test
│   ├── models.py              # TRACE transformer + InfoNCE contrastive (PyTorch)
│   └── train.py               # contrastive pretrain + supervised fine-tune
├── scripts/
│   └── run_demo.py            # end-to-end demo on synthetic data
├── requirements.txt
└── LICENSE
```

The **evaluation core** (`data`, `metrics`, `baselines`, `tsv_test`) runs on **NumPy
alone**. The full TRACE model needs **PyTorch**; XGBoost / scikit-learn baselines are
optional.

---

## Quickstart

```bash
# 1. install (core only needs numpy/scipy; full method needs torch)
pip install -r requirements.txt

# 2. run the end-to-end demo on synthetic data
python scripts/run_demo.py --n 4000

# cold-start (90-day feature window) variant
python scripts/run_demo.py --n 4000 --coldstart
```

The demo generates a synthetic customer panel with **both** a latent-wealth confound
and a genuine trajectory signal, trains the baselines (and TRACE if PyTorch is
installed), and prints the full metric bundle plus the TSV-test verdict.

### Using the API directly

```python
from trace import data, baselines, metrics, tsv_test

train = data.make_synthetic(n=4000, seed=0)
test  = data.make_synthetic(n=4000, seed=1)

X_tr, X_te = data.rfm_feature_matrix(train), data.rfm_feature_matrix(test)
model = baselines.NumpyLogisticRegression().fit(X_tr, train.y)
scores = model.predict_proba(X_te)

print(metrics.summary(test.y, scores))
print(tsv_test.run_tsv_test(test.y, scores, test.feature_spend, test.mid_mask).as_dict())
```

---

## The TSV-test in one function

```python
from trace.tsv_test import run_tsv_test

res = run_tsv_test(
    y_true=test.y,
    model_scores=scores,
    feature_spend=test.feature_spend,   # avg spend in the feature window
    mid_mask=test.mid_mask,             # bottom-75% feature-spend customers
)
# res.auc_full, res.auc_restricted, res.auc_drop, res.naive_f1, res.model_f1, res.passed
```

Drop it into any CLV pipeline: pass your model's scores, the customers'
feature-window spend, and a mask for the mid-spend subpopulation.

---

## Using real data

`make_synthetic` mirrors the structure expected from a real transaction panel (e.g.
the American Express transaction dataset): per-customer event sequences
`[mcc, amount_bucket, day]`, engagement counts, RFM aggregates, a top-decile spend
label, and a strict feature/label temporal split. Replace the synthetic generator
with your own loader producing a `trace.data.Dataset` and the rest of the pipeline
(models, metrics, TSV-test) works unchanged.

---

## Status & honest scope

This is a **methodology + reference-implementation** release. The paper states
empirical results as **pre-registered design targets**; the code reproduces the full
pipeline and TSV-test on **synthetic** data. Running it on a real labeled panel is
the natural next step to turn the targets into measured results.

## Citation

```bibtex
@misc{gowda2026trace,
  title  = {TRACE: Auditing Trajectory Signal in Early High-Value Customer Prediction},
  author = {Chandana S Gowda},
  year   = {2026},
  note   = {https://github.com/chandanasg5-cloud/Customer-Lifetime-Value-CLV-Customer-Segmentation}
}
```

## License

MIT — see [`LICENSE`](LICENSE).
