# VitalDB Intraoperative Event Forecasting

Academic research starter project for studying whether recent intraoperative vital signs predict hypotension and oxygen desaturation in a future window. The planned dataset is VitalDB.

> **Research only:** This project is not a medical device and must not be used for patient care, diagnosis, treatment, or real-time clinical decisions. The specification's real-world trial and self-updating ideas are not implemented here.

## What is included

- YAML configuration for the proposed event definitions, window design, signal ranges, and local paths.
- A VitalDB case loader with Parquet caching. Track names are configurable because the live VitalDB inventory must be confirmed before downloading.
- Signal cleaning/resampling, data-quality summaries, leakage-conscious feature windows, and Design A / Design B labels.
- Case/patient-grouped train/validation/test splitting.
- Synthetic unit tests for event durations, gaps, boundaries, design filtering, and split leakage.

This is the starter data pipeline, not the complete specification: model training, confidence intervals, SHAP, Streamlit, and feedback/update simulation remain future work.

## Setup

Use Python 3.11 or 3.12:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest
```

## Before using VitalDB

1. Read and follow the current VitalDB/PhysioNet access terms, permitted-use conditions, and citation requirements.
2. Confirm track names and sampling rates from the live inventory. Edit `configs/config.yaml`; do not assume the example track names are correct.
3. Keep downloaded/raw data under the ignored `data/raw/` directory. Never commit patient-level or case-level source data.
4. Review event definitions, artifact rules, case exclusions, and the feasibility gate with the project supervisor. Freeze the approved choices in the config before model training.

The loader downloads only the tracks selected in `configs/config.yaml` and stores a local Parquet cache. For example:

```python
from anesthesia_aml.data_loading import VitalDBLoader

loader = VitalDBLoader("configs/config.yaml")
signals = loader.load_case(case_id=1)
```

VitalDB access may require network access and agreement to the dataset terms. The unit tests use synthetic signals and do not download data.

## Build windows from a loaded case

```python
from anesthesia_aml.windows import build_case_windows

windows = build_case_windows(
    signals=signals,
    case_id="local-case-001",
    anesthesia_start_s=0,
    anesthesia_end_s=3 * 60 * 60,
    config_path="configs/config.yaml",
    design="B",
)
```

`signals` must contain `timestamp_s` and canonical `MAP` and `SpO2` columns; `HR` is optional. The returned table keeps case/time/label metadata separate from model feature columns. Do not feed `case_id`, patient IDs, timestamps, labels, or other metadata into a model.

## Reproducibility and data governance

Set the seed and protocol parameters in `configs/config.yaml`. `data/raw/`, `data/processed/`, model artifacts, split ID files, local caches, and generated reports are excluded from Git. Do not place identifiers or patient data in exported reports or the demo. This starter does not perform re-identification, clinical deployment, or automatic model updates.

## References to verify and cite in the final report

- VitalDB: <https://vitaldb.net/>
- PhysioNet VitalDB: <https://physionet.org/content/vitaldb/>
- VitalDB Python package: <https://github.com/vitaldb/vitaldb-python>

Add peer-reviewed sources supporting the selected event definitions and prediction design after supervisor review.