# DEMO TALK TRACK — 2 Minutes

> **Context**: Ministry of AYUSH Problem Statement 3 — EHR Support, Outbreak Intelligence, Personalised AYUSH Recommendations

---

## [0:00–0:20] Opening Hook

*"Good morning. Our team is building an AI-powered Clinical Decision Support system specifically designed for AYUSH practitioners. Today I'll show you three validated AI outputs that address PS-3's core challenges: smarter diagnosis, faster outbreak detection, and knowledge-grounded recommendations."*

---

## [0:20–0:50] Output A — Clinical Decision Support

*"First, our Clinical Decision Support engine. We trained on the AyurGenixAI dataset — real Ayurvedic clinical data covering symptoms, diagnosis, and treatment patterns."*

*"Given a patient's symptoms, our model returns the top 3 most likely diagnoses with confidence scores. This isn't replacing the Vaidya — it's augmenting their differential diagnosis. We achieve [F1-macro] with [balanced accuracy], validated through 5-fold cross-validation."*

*"We also built a Lifestyle Focus track specifically for hypertension, obesity, and kidney stone variants — the preventive care priorities AYUSH emphasises."*

**[Show: confusion matrix, feature importance plot]**

---

## [0:50–1:15] Output B — Outbreak Spike Predictor

*"Second, our Early Warning system. We created a syndromic surveillance model that predicts disease spikes one week in advance, analysed across six Indian health regions."*

*"Using rolling epidemiological statistics and lag features, we achieve [AUC-ROC] for spike prediction. This gives district health officers critical lead time to pre-position medicines and alert AYUSH centres."*

**[Show: ROC curve, confusion matrix]**

---

## [1:15–1:40] Output C — Knowledge QA + RAG

*"Third, we evaluated AI readiness for Ayurveda knowledge using BhashaBench-Ayur — a 15,000-question benchmark in English and Hindi. Our baseline achieves [accuracy] — establishing a clear path for Round 2 fine-tuning."*

*"We've also built a Retrieval-Augmented Generation pipeline grounded in Charaka Samhita and AYUSH protocols. Every recommendation traces back to an authoritative source — no hallucinations."*

**[Show: accuracy breakdown chart, RAG retrieval demo]**

---

## [1:40–2:00] Safety & Next Steps

*"Every prediction includes explainability — SHAP plots and feature importance — so doctors see WHY the AI recommends what it does. We've built in drift monitoring, calibration checks, and mandatory human review."*

*"In Round 2, we'll integrate this into an EHR-ready interface with real-time inference under 10 milliseconds per patient. Thank you."*

---

> **Tip**: Replace bracketed placeholders with actual numbers from `artifacts/best_models.json` before presentation.
