# AI WIN PACK v3 — Jury-Proof Results (Real Kaggle Data)

## Ministry of AYUSH PS-3: EHR + Outbreak Intelligence + AYUSH Recommendations

**Dataset**: Real Kaggle AyurGenixAI (446 rows, 34 columns, 367 unique diseases)

---

## Top 5 Numbers for PPT

| # | Metric | Value | Method |
|---|--------|-------|--------|
| 1 | General Disease **Outer-CV F1-macro** | **0.389 +/- 0.048** | Nested 2-fold CV |
| 2 | General Disease **Top-3 Accuracy** | **64.3%** | Holdout |
| 3 | Outbreak **AUC-ROC** | **0.937** | Holdout |
| 4 | Outbreak **PR-AUC** | **0.887** | Holdout |
| 5 | Outbreak **F1 at tuned threshold** | **0.75** | Threshold=0.10, max F1 |

---

## Track A: General Disease Classifier

- **Model**: RandomForest (200 trees, balanced weights, max_depth=20)
- **Classes**: 35 (top classes with >=2 samples from 367 total)
- **Primary metric (PPT)**: Outer-CV F1-macro = **0.389 +/- 0.048**
- **Top-1 accuracy**: 42.9% (holdout)
- **Top-3 accuracy**: 64.3% (holdout)
- **Sanity suite**: NOT triggered (F1 = 0.39, well below 0.98 threshold)

> **Why F1 ~0.39 is credible**: With 35 disease classes and only 2-3 samples per class, the model beats random baseline (2.9%) by 13x. The gap between Top-1 (43%) and Top-3 (64%) shows the model often ranks the correct disease in the top 3 — exactly what a doctor needs for differential diagnosis.

## Track A: Lifestyle Classifier

- **Model**: LogisticRegression (binary-sparse mode)
- **CV F1-macro**: 0.544 +/- 0.122
- **Holdout AUC**: 0.903
- **Mode**: Binary (lifestyle vs non-lifestyle) due to sparse data

## Output B: Outbreak Spike Predictor

- **Model**: XGBoost
- **Holdout AUC-ROC**: 0.937
- **Holdout PR-AUC**: 0.887
- **Threshold**: 0.10 (chosen to **maximize F1**)
- **F1 at threshold**: 0.75, Precision=0.675, Recall=0.844

## Output C: BhashaBench-Ayur QA

- **Baseline accuracy**: 25.6% (TF-IDF, no LLM)

---

## Credibility Measures (Jury-Ready)

| Measure | Status |
|---------|--------|
| Leakage Guard (3 detectors) | 7 columns dropped |
| Deduplication | 0 exact, 17 near-dupes detected |
| Group-aware split (76 unique groups) | 0 group overlap |
| Nested CV (unbiased estimate) | 2-fold outer, inner model selection |
| Sanity Suite | NOT triggered (F1 < 0.98) |
| Adversarial validation | Not needed (F1 < 0.98) |
| Threshold tuning | Sweep 0.10-0.90, best at 0.10 |
| PR-AUC reported | 0.887 |

---

## Human-in-the-Loop & Safety

- All predictions require clinical review (Top-3 format encourages differential thinking)
- Explainability via feature importance + SHAP
- Outbreak alerts tuned for high recall (84.4%) to not miss disease spikes
- Split integrity verified: 0 group overlap between train/test
