# Intraoperative Anesthesia Event Forecasting (VitalDB)

An end-to-end, leakage-audited machine learning pipeline and real-time clinical decision-support prototype for forecasting **new-onset intraoperative hypotension** (`MAP < 65 mmHg` for >= 60 s) and **oxygen desaturation** (`SpO2 < 90%` for >= 30 s) 5 minutes ahead using high-resolution physiological waveforms from **3,212 adult surgical cases** in VitalDB.

> **Research & Educational Prototype Only:** This project is not a cleared medical device and must not be used for real-time patient care, diagnosis, or clinical decision-making.

---

## Key Highlights & Experimental Findings

- **Strict Anti-Leakage Architecture (Design B):** Excludes windows where the patient is already below the clinical threshold at prediction time, enforces patient/case-grouped `train` / `validation` / `test` splits with zero overlap, fits all preprocessors and isotonic calibrators strictly on training/validation partitions, and evaluates with **case-clustered bootstrap confidence intervals** and **5-minute refractory alarm-episode metrics**.
- **Calibrated Tabular Baselines Beat Clinical Persistence:**
  - **Hypotension (`4.43%` prevalence):** Isotonic-calibrated XGBoost achieves **PR-AUC `0.2928` `[0.2587, 0.3263]`** and **ROC-AUC `0.8835`**, outperforming Persistence (`PR-AUC 0.2171`) while reducing false alarm episodes per case from `13.12` to `9.77` at `73.75%` event recall.
  - **Desaturation (`0.087%` prevalence):** Isotonic-calibrated XGBoost achieves **PR-AUC `0.0730` `[0.0155, 0.2153]`** (**84x above random chance**) and **ROC-AUC `0.8968`**, cutting false alarms per case by **91.5%** (`36.05` -> `3.05`).
- **Multi-Task vs. Single-Task Neural Networks (5-Seed Benchmark):** Shared-trunk neural networks with Kendall homoscedastic uncertainty weighting exhibited **negative transfer** on hypotension (`Delta PR-AUC = -0.0251 [-0.0347, -0.0138]`) due to ~50x task-prevalence asymmetry, demonstrating why task-specific models are safer for clinical deployment.
- **SHAP Explainability & Feature Ablations:** Global and per-window SHAP explanations confirm physiologically grounded drivers (`MAP_last`, `MAP_std`, `MAP_min` for hypotension; `SpO2_std`, `SpO2_min`, `static_bmi`, `SpO2_slope` for desaturation), and ablation experiments verify robustness without static patient features (`ROC-AUC 0.8964`).
- **Doctor-in-the-Loop Continual Learning:** Online threshold recalibration from clinician alert feedback reduces false alarms per hour by **17.6%** (hypotension) and **48.2%** (desaturation) while preserving ranking discrimination, whereas direct online weight updates suffer severe selection-bias drift.

---

## Repository Structure

```text
├── app/
│   └── app.py                          # Interactive Streamlit clinical replay & feedback dashboard
├── configs/
│   └── config.yaml                     # Frozen clinical thresholds, windowing, and split settings
├── reports/
│   ├── figures/                        # Global SHAP feature-importance plots
│   └── tables/                         # Benchmark, multi-task, ablation, error, and continual learning CSVs
├── scripts/
│   ├── feasibility.py                  # Pilot target feasibility & threshold sensitivity ladder
│   ├── build_dataset.py                # VitalDB case ingestion, filtering, and sliding-window generation
│   ├── train_all.py                    # Calibrated baseline training & case-clustered bootstrap evaluation
│   ├── run_multitask_experiment.py     # 5-seed Single-Task vs. Multi-Task neural network benchmark
│   ├── run_explainability.py           # Global/local SHAP explanations & TP/FP/FN clinical error analysis
│   ├── run_ablation_and_checks.py      # Desaturation feature-ablation checks
│   ├── run_continual_simulation.py     # Chronological doctor-in-the-loop adaptation simulation
│   └── replay_simulator.py             # CLI minute-by-minute surgical case replay
├── src/anesthesia_aml/                 # Core modular Python package (preprocessing, labels, windows, alarms, models, explainability, feedback)
├── tests/                              # 28 automated pytest unit tests (labels, anti-leakage, splits, alarms, update rules)
└── MODEL_CARD.md                       # Clinical intended use, operating metrics, and safety limitations