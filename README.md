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
- **RandomizedSearchCV** — Efficient hyperparameter search over both Random Forest and HistGBM

---

## Results

Run the notebook to produce the full results table. The original naive approach (no oversampling, raw ICD codes, only LR tuned) achieved a best F1 of 0.257. The improvements above are designed to meaningfully exceed that.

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
│   └── final_report.pdf        <- Project write-up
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
