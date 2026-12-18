# Financial-Consumer-Complaint-Triage-and-Explainability-System

An end-to-end Applied NLP pipeline built on Consumer Financial Protection Bureau (CFPB) consumer complaints. It routes unstructured financial narratives across **8 product departments** using a fine-tuned **RoBERTa-base** classifier, isolates low-confidence tickets for **Human Review**, flags legal/fraud risks via auditable word-boundary rules, produces abstractive summaries (**DistilBART-CNN**), and explains individual predictions using **LIME**.

## Key Results (Untouched Test Set, n = 8,000)

| Model / Strategy | Coverage | Accuracy | Macro F1 | Statistical & Operational Notes |
| :--- | :---: | :---: | :---: | :--- |
| **TF-IDF + Logistic Regression** (`C=2.0`, 30K n-grams) | 100.0% | 84.16% | 0.8424 | Tuned classical baseline |
| **Fine-Tuned RoBERTa-base** (384 tokens, FP16, 3 epochs) | 100.0% | **85.75%** | **0.8576** | Statistically significant gain (McNemar *p* = `4.02e-06`) |
| **RoBERTa + Confidence Routing** (threshold = 0.70) | **90.0%** | **90.13%** | — | Escalates ambiguous 10.0% (46.31% raw acc) to human agents |

## Pipeline Architecture
1. **Data Engineering:** Streamed 278,779 CFPB records to curate a balanced **40,000-complaint dataset** (5,000 per class across 8 consolidated categories) with regex preprocessing that removes `XXXX` redaction masks while preserving negations and punctuation.
2. **Leak-Free Evaluation:** Stratified **28,800 Train / 3,200 Validation / 8,000 Test** split. Regularization (`C`) and the auto-routing confidence threshold (`0.70`) were selected strictly on Validation.
3. **Multi-Task Inference & Explainability:**
   - **Classification & Routing:** Fine-tuned `roberta-base` with softmax confidence gating.
   - **Urgency Triage:** Deterministic word-boundary rule engine surfacing exact trigger keywords (`fraud`, `foreclosure`, `harassing`, etc.).
   - **Abstractive Summarization:** `sshleifer/distilbart-cnn-12-6` with a short-text guard against hallucinations.
   - **Explainability:** Token-level **LIME** attribution plots for compliance auditing and error analysis.

## Visual Evaluation & Explainability

### Benchmark Comparison & Confidence Routing Trade-Off
![Evaluation Dashboard](artifacts/evaluation_dashboard.png)

### 8-Class Normalized Confusion Matrix (n = 8,000)
![Confusion Matrix](artifacts/confusion_matrix.png)

### LIME Word-Attribution Explainability
![LIME Explanation](artifacts/lime_explanation.png)

## Repository Structure
```text
├── cfpb_complaint_triage.ipynb   # Full reproducible pipeline (EDA -> Baseline -> RoBERTa -> Evaluation -> Triage & LIME)
├── artifacts/
│   ├── confusion_matrix.png
│   ├── evaluation_dashboard.png
│   ├── lime_explanation.png
│   ├── lime_explanation.html
│   ├── baseline_metrics.json
│   ├── transformer_metrics.json
│   ├── routing_config.json
│   └── label_mapping.json
├── requirements.txt
├── .gitignore
└── README.md
```
