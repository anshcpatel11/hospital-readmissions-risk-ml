# Predicting 30-Day Hospital Readmission Risk

**Ansh Patel** — [github.com/anshcpatel11](https://github.com/anshcpatel11)

Machine learning pipeline to predict whether a diabetic patient will be readmitted to hospital within 30 days of discharge, using the UCI Diabetes 130-US Hospitals dataset (101,766 encounters across 130 US hospitals, 1999–2008).

The central challenge is severe class imbalance — only ~11% of encounters result in 30-day readmission. Most naive approaches default to predicting the majority class, achieving high accuracy but near-zero recall on the cases that actually matter clinically.

---

## Problem

Hospital readmissions within 30 days are costly, often preventable, and a key quality metric for healthcare providers. Identifying high-risk patients at discharge enables targeted interventions: closer follow-up, medication review, care coordination. This project frames 30-day readmission as a binary classification task and evaluates whether ML can provide actionable predictive signal from structured EHR data.

---

## Key Techniques

- **Patient-level train/test split** — `GroupShuffleSplit` on `patient_nbr` so no patient appears in both train and test (verified: 0 overlapping patients). Many patients have multiple encounters, and a row-level split lets the model see the same person at test time.
- **Leak-free oversampling** — `RandomOverSampler` (3:1 majority:minority) runs inside an `imblearn` pipeline, so it is applied only when fitting — on each CV training fold during tuning, never on validation folds or the test set
- **ICD-9 code grouping** — 900+ raw diagnosis codes mapped into broad clinical disease categories, reducing feature dimensionality while retaining all three diagnosis columns
- **Threshold optimization** — Decision threshold swept across 0.05–0.95; default 0.5 is not necessarily optimal for imbalanced medical data
- **HistGradientBoosting** — sklearn's fast native gradient boosting with built-in class weighting
- **RandomizedSearchCV** — Hyperparameter search (20 candidates × 5-fold stratified CV, optimizing F1) over both Random Forest and HistGradientBoosting

---

## Results

Evaluated on a held-out, patient-disjoint test set of 20,153 encounters (10.7% positive).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **HistGradient Boosting (baseline)** | 0.6599 | 0.1711 | 0.5686 | **0.2630** | **0.6687** |
| Random Forest (tuned + opt. threshold) | 0.7401 | **0.1875** | 0.4305 | 0.2612 | 0.6572 |
| HistGradBoost (tuned + opt. threshold) | 0.7291 | 0.1832 | 0.4449 | 0.2596 | 0.6587 |
| Random Forest (baseline) | 0.6523 | 0.1630 | 0.5458 | 0.2510 | 0.6524 |
| Decision Tree (baseline) | 0.6328 | 0.1601 | **0.5746** | 0.2504 | 0.6457 |
| Logistic Regression (baseline) | 0.6621 | 0.1590 | 0.5049 | 0.2418 | 0.6357 |

Baseline HistGradientBoosting gives the best F1 (0.263), the best ROC-AUC (0.669), and 57% recall. Tuning plus threshold optimization trades recall for precision and accuracy but does not improve F1 — the top three models are within 0.004 F1 of each other. Average precision is ~0.20 against a no-skill baseline of 0.107. Overall, structured EHR features provide modest but real predictive signal for 30-day readmission, consistent with how difficult this problem is in practice.

![Precision-recall curves](plots/precision_recall_curves.png)

Top predictors (tuned Random Forest): number of prior inpatient visits, discharge disposition, number of lab procedures, number of medications, and time in hospital.

### Fixing data leakage

An earlier version of this pipeline reported cross-validated F1 of ~0.63 during tuning, far above its test F1 of ~0.28. Two sources of leakage caused this:

1. **Oversampling before cross-validation.** The training set was oversampled once, globally, before `RandomizedSearchCV`, so duplicated minority rows landed in both the training and validation sides of each CV fold.
2. **Encounter-level split.** The same `patient_nbr` could appear in both train and test.

After moving oversampling inside the pipeline and splitting by patient, best CV F1 is **0.273** (Random Forest) and **0.278** (HistGradientBoosting) — now in line with test F1 (~0.26), so the validation scores are an honest guide for model selection. Test metrics are slightly lower than before because the test set no longer contains patients seen during training.

### Limitations and next steps

- **Threshold tuned on the test set.** A separate validation split (or tuning the threshold within CV) would avoid slightly optimistic thresholded metrics.
- **Modest signal.** ROC-AUC of ~0.67 limits standalone use; the model is better suited as one input to clinical decision support than as an autonomous classifier.
- **Dated data.** The dataset covers 1999–2008 and may not reflect current care practices; features like race may encode access patterns rather than clinical risk.

---

## Dataset

UCI Diabetes 130-US Hospitals dataset. Download `diabetic_data.csv` from:
https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008

Place the file in `data/diabetic_data.csv` before running the notebook.

---

## Repo Structure

```
├── data/
│   ├── diabetic_data.csv       <- Download separately (see above)
│   ├── IDS_mapping.csv         <- Admission/discharge code mappings
│   └── README.txt              <- Download instructions
├── notebooks/
│   └── hospital_readmission_project.ipynb
├── plots/                      <- Saved visualizations (auto-created by notebook)
├── report/
│   └── Report_Readmission_Risk.pdf   <- Project write-up
└── requirements.txt
```

---

## Setup

```bash
pip install -r requirements.txt
```

Open and run `notebooks/hospital_readmission_project.ipynb` (requires `imbalanced-learn`, included in `requirements.txt`). Plots save to a `plots/` folder relative to the directory Jupyter is launched from. Full run time is roughly 10 minutes on a 4-core machine, mostly hyperparameter search.

---

## References

- Strack et al. (2014). Impact of HbA1c measurement on hospital readmission rates. *BioMed Research International*.
- UCI Machine Learning Repository. Diabetes 130-US Hospitals dataset.
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR 12*.
