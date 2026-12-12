# Model Card: Intraoperative Anesthesia Event Forecasting (VitalDB)

## 1. Model Overview
- **Task:** Real-time 5-minute horizon forecasting of new-onset intraoperative **hypotension** (MAP < 65 mmHg for >= 60 s) and **desaturation** (SpO2 < 90% for >= 30 s) using 5-minute historical vital-sign windows (60 s stride).
- **Benchmark Design:** Design B (strictly excludes windows where the patient is already below the threshold at prediction time).
- **Primary Model:** Isotonic-calibrated `XGBClassifier` trained on 3,212 adult surgical cases from VitalDB (patient/case-grouped `train` / `validation` / `test` splits).

## 2. Headline Test-Set Performance (Design B)
| Target | Prevalence | Persistence PR-AUC | Calibrated XGBoost PR-AUC (95% CI) | ROC-AUC (95% CI) | Alarm Precision | False Alarms / Case (5-min refractory) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hypotension** | 4.43% | 0.2171 | **0.2928** [0.2587, 0.3263] | **0.8835** [0.8727, 0.8940] | 0.1706 | 9.77 (vs. 13.12 persistence) |
| **Desaturation** | 0.087% | 0.0645 | **0.0730** [0.0155, 0.2153] | **0.8968** [0.7985, 0.9681] | 0.0102 | 3.05 (vs. 36.05 persistence) |

## 3. Key Experimental Findings
- **Multi-Task vs. Single-Task Learning:** A 5-seed shared-trunk neural network with Kendall uncertainty weighting showed **negative transfer** on hypotension (`Delta PR-AUC = -0.0251 [-0.0347, -0.0138]`) due to ~50x prevalence asymmetry between hypotension and desaturation; task-specific models are recommended.
- **SHAP Explainability & Ablations:** Hypotension alerts are driven by `MAP_last`, `MAP_std`, `MAP_min`, and `MAP_below`. Desaturation alerts are driven by `SpO2_std`, `SpO2_min`, `static_bmi`, and `SpO2_slope`, and remain robust when static features and `SpO2_std` are ablated (`ROC-AUC 0.8957`).
- **Continual Learning:** Online threshold recalibration from clinician alert feedback reduces false alarms per hour by 17.6% (hypotension) and 48.2% (desaturation) without degrading ranking discrimination, whereas direct online weight updates suffer severe selection-bias drift.

## 4. Intended Use, Limitations, & Clinical Safety
- **Intended Use:** Research and educational clinical decision-support prototype; **not** a cleared medical device.
- **Limitations:** Trained on a single-center South Korean surgical cohort (VitalDB); desaturation test prevalence is very low (0.087%, 17 event cases), resulting in wide precision confidence intervals and low absolute positive predictive value (~1%).