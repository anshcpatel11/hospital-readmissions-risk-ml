# Predicting 30-Day Hospital Readmission Risk

**Ansh Patel** — [github.com/anshcpatel11](https://github.com/anshcpatel11)

Machine learning pipeline to predict whether a diabetic patient will be readmitted to hospital within 30 days of discharge, using the UCI Diabetes 130-US Hospitals dataset (101,766 encounters across 130 US hospitals, 1999–2008).

The central challenge is severe class imbalance — only ~11% of encounters result in 30-day readmission. Most naive approaches default to predicting the majority class, achieving high accuracy but near-zero recall on the cases that actually matter clinically.

---

## Problem

Hospital readmissions within 30 days are costly, often preventable, and a key quality metric for healthcare providers. Identifying high-risk patients at discharge enables targeted interventions: closer follow-up, medication review, care coordination. This project frames 30-day readmission as a binary classification task and evaluates whether ML can provide actionable predictive signal from structured EHR data.

---

## Key Techniques

- **ICD-9 code grouping** — 900+ raw diagnosis codes mapped to 10 clinical disease categories, reducing feature dimensionality while retaining all three diagnosis columns
- **Random oversampling** — Training set resampled to 3:1 class ratio to address the 9:1 class imbalance
- **Threshold optimization** — Decision threshold swept across the precision-recall curve; default 0.5 is suboptimal for imbalanced medical data
- **HistGradientBoosting** — sklearn's fast native gradient boosting with built-in class weighting
- **RandomizedSearchCV** — Hyperparameter search (20 candidates × 5-fold CV) over both Random Forest and HistGradientBoosting

---

## Results

Evaluated on a held-out test set of 20,354 encounters (11.2% positive).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest (tuned + opt. threshold)** | 0.7468 | 0.2059 | 0.4443 | **0.2814** | 0.6701 |
| HistGradient Boosting (baseline) | 0.6600 | 0.1814 | **0.5830** | 0.2768 | **0.6827** |
| Random Forest (baseline) | 0.6795 | 0.1848 | 0.5487 | 0.2764 | 0.6708 |
| HistGradBoost (tuned + opt. threshold) | 0.7452 | 0.2009 | 0.4311 | 0.2740 | 0.6607 |
| Decision Tree (baseline) | 0.6091 | 0.1654 | 0.6187 | 0.2610 | 0.6509 |
| Logistic Regression (baseline) | 0.6573 | 0.1698 | 0.5328 | 0.2576 | 0.6493 |

The tuned Random Forest achieved the best F1 (0.281 vs. 0.258 for logistic regression). Baseline HistGradientBoosting offers the best ranking ability (ROC-AUC 0.683) and highest recall (58%), making it the stronger choice when catching readmissions matters more than precision. Overall, structured EHR features provide modest predictive signal for 30-day readmission, consistent with how difficult this problem is in practice.

![Precision-recall curves](plots/precision_recall_curves.png)

Top predictors (tuned Random Forest): number of prior inpatient visits, number of lab procedures, number of medications, discharge disposition, and time in hospital.

### Limitations and next steps

- **Oversampling before cross-validation inflated tuning scores.** Cross-validated F1 during the search (~0.63) far exceeded test F1 (~0.28), because duplicated minority rows appear in both training and validation folds. Oversampling inside each fold (e.g. an `imblearn` pipeline) would give honest validation scores and better hyperparameter selection.
- **Encounter-level split.** Patients with multiple encounters can appear in both train and test; grouping the split by `patient_nbr` would give a more realistic estimate.
- **Threshold tuned on the test set.** A separate validation split would avoid slightly optimistic thresholded metrics.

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

Open and run `notebooks/hospital_readmission_project.ipynb`. All plots save to `plots/`.

---

## References

- Strack et al. (2014). Impact of HbA1c measurement on hospital readmission rates. *BioMed Research International*.
- UCI Machine Learning Repository. Diabetes 130-US Hospitals dataset.
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR 12*.
