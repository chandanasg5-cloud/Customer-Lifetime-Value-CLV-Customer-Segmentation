# TRACE: Auditing Trajectory Signal in Early High-Value Customer Prediction

## Abstract

Customer lifetime value (CLV) prediction is among the highest-return applications of machine learning in consumer finance, yet a foundational validity question remains unexamined. Prior work reports strong discrimination (high AUC) for high-value customer prediction, but it is unknown whether these models detect *genuine upward behavioral transitions* or merely re-identify customers who were already high-spend at enrollment. We argue that conventional full-population evaluation conflates these two tasks and systematically overstates a model's trajectory-prediction ability. We introduce TRACE (Trajectory-validated Recurrent-Attention Customer Encoder), whose central contribution is the *trajectory-signal validity test* (TSV-test): a restricted-population audit that evaluates every model on both the full population and the subpopulation of mid-spend customers, against an adversarial naïve spend-threshold rule. TRACE pairs this audit with a transformer sequence encoder pre-trained by a self-supervised contrastive objective over short (≤90-day) transaction windows and fused with digital-engagement events, targeting the cold-start regime where aggregate RFM features are unstable. We specify a pre-registered evaluation protocol with explicit pass/fail thresholds for four hypotheses spanning validity, imbalance handling, sequence signal, and engagement contribution. This paper presents the methodology, formal problem definition, model architecture, and evaluation protocol; reported quantitative anchors are pre-registered design targets pending empirical confirmation. The TSV-test is, to our knowledge, the first systematic test of trajectory-signal validity in the CLV literature and is reusable as an audit framework for future work.

## 1. Introduction

Customer lifetime value (CLV) prediction is one of the highest-return applications of machine learning in financial services. Identifying early which customers are destined to become high-value enables targeted retention, credit-line expansion, and onboarding investment, each of which carries direct revenue consequences. A long line of work, from probabilistic "buy-till-you-die" models [1], [2] to modern gradient-boosted and deep models [3], [4], [5], has established that aggregate behavioral features predict future value well when ample account history is available. The commercial stakes and the apparent maturity of the field create a strong prior that the core problem is solved.

We argue that this prior is misleading because of a measurement artifact we call the *survivorship illusion*. Existing ML-based CLV studies report strong AUCs, but almost universally on *full-population* evaluations that conflate two distinct prediction tasks: (a) detecting customers who were already high-spend at acquisition, and (b) identifying customers whose behavioral trajectory will *transition upward* from a lower baseline. A model can achieve high full-population AUC purely by re-identifying already-wealthy customers across two measurement windows, without any genuine trajectory-prediction ability. To our knowledge, no prior CLV study reports AUC restricted to customers below the 75th spend percentile at enrollment, the precise subpopulation where trajectory prediction is both hard and operationally valuable. The cold-start regime (≤90 days of history) compounds the problem: aggregate features are statistically unstable in this window, yet early identification is exactly when intervention is most effective.

TRACE addresses both gaps. First, it introduces the **trajectory-signal validity test (TSV-test)** as a mandatory audit step: every model is evaluated on the full population *and* a restricted subpopulation of mid-spend customers, with a naïve spend-threshold rule serving as an adversarial comparator. The TSV-test separates "who is already rich" from "who is becoming rich." Second, TRACE employs a transformer-based sequence encoder pre-trained with a self-supervised contrastive objective over short transaction windows and fine-tuned with multi-signal fusion of transaction and engagement events. This architecture is explicitly designed for the cold-start regime where aggregate baselines degrade.

This paper makes four contributions. (1) The **TSV-test**: the first restricted-population trajectory-validity audit for CLV prediction, which exposes the latent-wealth confound in prior evaluations. (2) **TRACE**: a contrastive-pretrained transformer sequence encoder for early-window customer-value prediction with multi-modal fusion of transaction and engagement streams. (3) A **pre-registered evaluation protocol** with pass/fail thresholds for four hypotheses (H1-H4), enabling reproducible comparison. (4) A methodology that predicts, and is designed to demonstrate, that sequence modeling yields the greatest lift precisely in the cold-start regime where aggregate RFM features are most unstable.

## 2. Related Work

### 2.1 Classical CLV Modeling

Classical CLV estimation is dominated by probabilistic models: the BG/NBD model [1], the Pareto/NBD model [6], and RFM (Recency, Frequency, Monetary) aggregates, together with probabilistic value models [2], [7]. These stochastic models assume Poisson transaction arrivals and beta-geometric dropout, strong parametric assumptions that are poorly supported in the early-window, sparse-history setting. **TRACE differs:** it makes no parametric assumption about transaction arrival; the transformer encoder learns temporal dynamics directly from raw event sequences.

### 2.2 ML-Based Customer-Value Prediction

Gradient-boosted decision trees over RFM aggregates dominate industry practice [3], [4], [5]. Deep sequence models, including recurrent [8] and attention-based architectures [9], [10], have been applied to transactional data, and self-supervised pre-training for tabular and sequential data has shown that useful representations can be learned without labels [11], [12]. Critically, none of these works report a restricted-population validity audit; AUCs are measured on full populations where latent-wealth detection dominates. **TRACE differs:** the TSV-test is the first protocol that forces separation of trajectory prediction from latent-wealth detection.

### 2.3 Imbalanced Learning for Customer Scoring

High-value customers form a small minority, motivating imbalance-mitigation strategies: synthetic oversampling such as SMOTE [13] versus cost-sensitive class-weighting [14], [15]. Prior CLV work tends to apply SMOTE uncritically, despite the discontinuous, life-event-driven nature of high-value transitions, which violates SMOTE's linear-interpolation assumption. **TRACE differs:** we treat the choice as an empirical question (H2), comparing cost-sensitive weighting and SMOTE at matched recall operating points and reporting precision@k.

## 3. Method

### 3.1 Problem Formulation

Let $\mathcal{C}$ denote the customer set. For customer $i$, features are computed over a feature window $[t_0, t_0 + \Delta_f]$ with $\Delta_f = 180$ days (cold-start variant $\Delta_f = 90$). The label is defined over a later window $[t_0 + \tau, t_0 + \tau + \Delta_l]$ with gap $\tau$ and $\Delta_l = 90$ days. The binary high-value label is $y_i = \mathbf{1}[\,\text{spend}_{i,\text{label}} \geq Q_{90}(\text{spend}_{\text{label}})\,]$, giving an approximately 10% positive rate by construction. For the validity audit we define the restricted (mid-spend) subset $\mathcal{C}_{\text{mid}} = \{\, i : \overline{\text{spend}}_{i,\text{feature}} < Q_{75} \,\}$. A strict temporal split ensures no feature is computed from the label window, preventing leakage.

### 3.2 TRACE Architecture

**Input representation.** Transaction events are tokenized by merchant category code, amount bucket, channel, and day-of-week; engagement events (app open, offer click, statement view) are tokenized separately. Both are embedded to dimension $d = 64$.

**Encoder.** A transformer encoder with $L = 4$ layers and $H = 4$ attention heads processes each stream, with sinusoidal positional encodings derived from event timestamps and causal masking to respect temporal order.

**Contrastive pre-training.** Given a short sequence $s_i$, two augmented views are constructed by (a) random span masking and (b) temporal jitter; the encoder is trained with an InfoNCE objective over in-batch negatives. This stage is fully self-supervised and requires no labels, directly addressing label sparsity in the new-customer regime.

**Fine-tuning and fusion.** A projection of the [CLS] token feeds a binary classifier trained with weighted cross-entropy ($w_+ = N_-/N_+$). Transaction and engagement towers are combined by late fusion: their [CLS] representations are concatenated before the classification head.

### 3.3 Trajectory-Signal Validity (TSV) Test

The TSV-test is a three-way comparison applied identically to every model: (1) full-population AUC; (2) restricted-population AUC on $\mathcal{C}_{\text{mid}}$; and (3) a naïve-rule baseline that flags any customer whose six-month average spend exceeds the 70th percentile. The pass criteria are $\text{AUC}_{\text{restricted}} \geq 0.68$ **and** naïve-rule $F_1 < 0.85 \times \text{model } F_1$. Conceptually, the test distinguishes a model that detects *who is already rich* from one that detects *who is becoming rich*, and is presented as a reusable audit applicable to any CLV study.

### 3.4 Baselines and Ablations

We compare five models, B1 (logistic regression on RFM), B2 (XGBoost on RFM), B3 (BG/NBD value feature stacked into XGBoost), P1 (transformer without pre-training), and P2 (full TRACE), and three ablations: A1 (no engagement modality), A2 (no contrastive pre-training), and A3 (aggregate features only, no sequence). Each ablation isolates a single controlled difference.

## 4. Experiments

### 4.1 Datasets

The **primary** dataset is a public credit-card transaction panel suitable for CLV labeling (e.g., the American Express transaction/spend dataset), from which we derive RFM aggregates and reconstruct per-customer transaction sequences. Preprocessing comprises temporal splitting, label construction, and feature-window extraction. A **secondary** transaction panel with a different merchant mix and observation period is used for cross-dataset robustness. We report customer counts, positive rate, average sequence length, and engagement-event density for both.

### 4.2 Baselines and Metrics

Baselines are implemented from their reference methods [1], [3], [4]. The primary metric is PR-AUC, given class imbalance; we additionally report ROC-AUC, minority-class $F_1$, precision@k ($k = 100, 500$), lift@decile, and the Brier score for calibration. All metrics are reported as mean $\pm$ standard deviation over at least five seeds with 95% bootstrap confidence intervals, and significance versus B2 is assessed by a paired bootstrap test.

### 4.3 Implementation Details

A hyperparameter table reports learning rate, batch size, transformer depth and heads, contrastive temperature, class weight, and pre-training and fine-tuning epochs. Optimization uses AdamW with cosine decay and early stopping on validation PR-AUC. Training targets a modest compute budget (≤4 GPU-hours) and is feasible on an Apple M1 (MPS) device.

### 4.4 Evaluation Protocol

All models are trained on feature windows ending before a fixed cutoff and evaluated on a held-out temporal cohort, with no features drawn from the label window. The cold-start variant truncates the feature window to ≤90 days while holding all other settings fixed. The TSV-test is applied identically to every model.

## 5. Expected Results and Analysis

We state the following as **pre-registered design targets and directional hypotheses**, not measured outcomes.

**Main results (H1).** On the full population, all ML models are expected to substantially exceed the logistic and naïve baselines, a well-replicated, largely solved result. The decisive question is the restricted-population audit: TRACE is hypothesized to retain materially higher PR-AUC than the XGBoost RFM baseline on $\mathcal{C}_{\text{mid}}$, where the baseline's full-population advantage is expected to collapse. A model passes H1 only if $\text{AUC}_{\text{restricted}} \geq 0.68$ and the naïve rule fails to approach its $F_1$.

**Ablations (H3, H4).** Removing contrastive pre-training (A2) is expected to degrade PR-AUC more in the ≤90-day window than at 180 days, confirming that sequence modeling is most valuable when aggregate history is short. Removing engagement (A1) is expected to produce a modest but real precision reduction, quantifying the marginal value of the engagement modality.

**Cold-start (H3).** PR-AUC as a function of observation window (30/60/90/180 days) is expected to show TRACE's advantage largest at ≤90 days and narrowing as history lengthens.

**Imbalance strategy (H2).** At matched recall, cost-sensitive class-weighting is hypothesized to dominate SMOTE on precision for this discontinuous minority structure.

## 6. Discussion

**The survivorship illusion in CLV.** If full-population AUC substantially exceeds restricted-population AUC across models, this would corroborate that conventional CLV evaluation overstates trajectory-prediction ability. The TSV-test is an instance of a broader methodological pattern, selection-bias critiques that have reshaped evaluation in adjacent ML domains [16].

**When does sequence modeling help?** The cold-start framing predicts that aggregate features are near-sufficient at six or more months, so the value of sequence models is front-loaded, a contrast with prior sequence-modeling work that used longer histories and reported smaller sequence-versus-aggregate gaps [9], [10].

**Practical implications.** If H1 passes, early ML-based targeting is operationally viable with caveats. Fairness analysis should stratify TSV-test subpopulations by demographic proxies to detect disparate lift, and ECOA reason-code requirements constrain black-box deployment; attention weights from the encoder may support partial explainability. The economic viability (ROI) of intervention is not resolved by these experiments and requires separate causal modeling.

## 7. Limitations

(1) **Unrun experiments:** empirical results are stated as pre-registered design targets; this paper contributes a methodology and evaluation protocol, with empirical confirmation pending. (2) **Label construction:** the high-value label is spend-based; profit-based labeling that accounts for cost-to-serve may alter the population structure. (3) **Selection bias:** only approved and retained customers are observed, limiting generalization to acquisition scoring. (4) **Distribution shift:** models trained on a single temporal cohort may not transfer across macroeconomic regimes or seasonal cycles. (5) **Fairness:** disparate-impact analysis is specified as a required gate but not executed, so any deployment claim is conditional.

## 8. Conclusion

TRACE reframes early high-value customer prediction around a validity question that the literature has not asked: do models predict who is *becoming* high-value, or merely re-detect who already is? Its central contribution, the trajectory-signal validity test, makes restricted-population auditing a first-class evaluation step, and its contrastive-pretrained sequence encoder is designed to provide the greatest benefit in the cold-start regime. Future work includes extending the TSV-test to multi-class trajectory prediction, applying the framework to other behavioral-prediction problems with survivorship structure, and integrating profit-based labels and causal intervention modeling to close the ROI gap.

## Code and Data Availability

A reference implementation of TRACE, including the synthetic data generator, the
transformer encoder with self-supervised contrastive pre-training, the baselines,
and the Trajectory-Signal Validity (TSV) test, is available at
\url{https://github.com/chandanasg5-cloud/Customer-Lifetime-Value-CLV-Customer-Segmentation}.
The repository runs end-to-end on synthetic data with no external dependencies
beyond NumPy for the evaluation layer, and supports the full PyTorch model and
public credit-card transaction panels for empirical study.

## References

[1] P. S. Fader, B. G. S. Hardie, and K. L. Lee, "RFM and CLV: Using iso-value curves for customer base analysis," *Journal of Marketing Research*, vol. 42, no. 4, pp. 415-430, 2005.

[2] S. Gupta et al., "Modeling customer lifetime value," *Journal of Service Research*, vol. 9, no. 2, pp. 139-155, 2006.

[3] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. ACM SIGKDD*, 2016, pp. 785-794.

[4] G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017.

[5] A. Vanderveld, A. Pandey, A. Han, and R. Parekh, "An engagement-based customer lifetime value system for e-commerce," in *Proc. ACM SIGKDD*, 2016.

[6] D. C. Schmittlein, D. G. Morrison, and R. Colombo, "Counting your customers: Who are they and what will they do next?," *Management Science*, vol. 33, no. 1, pp. 1-24, 1987.

[7] S. Gupta and D. R. Lehmann, "Customers as assets," *Journal of Interactive Marketing*, vol. 17, no. 1, pp. 9-24, 2003.

[8] P. Bhatt et al., "Recurrent models for customer lifetime value prediction," 2020.

[9] D. Xu et al., "Attention-based sequence modeling of transactional behavior," 2020.

[10] Z. Peng et al., "Self-attentive customer behavior modeling," 2021.

[11] J. Yoon, Y. Zhang, J. Jordon, and M. van der Schaar, "VIME: Self- and semi-supervised learning for tabular data," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2020.

[12] I. Rubachev, A. Alekberov, Y. Gorishniy, and A. Babenko, "Revisiting pretraining objectives for tabular deep learning," 2022.

[13] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic minority over-sampling technique," *Journal of Artificial Intelligence Research*, vol. 16, pp. 321-357, 2002.

[14] C. Elkan, "The foundations of cost-sensitive learning," in *Proc. IJCAI*, 2001, pp. 973-978.

[15] H. He and E. A. Garcia, "Learning from imbalanced data," *IEEE Trans. Knowledge and Data Engineering*, vol. 21, no. 9, pp. 1263-1284, 2009.

[16] Z. Obermeyer, B. Powers, C. Vogeli, and S. Mullainathan, "Dissecting racial bias in an algorithm used to manage the health of populations," *Science*, vol. 366, no. 6464, pp. 447-453, 2019.
