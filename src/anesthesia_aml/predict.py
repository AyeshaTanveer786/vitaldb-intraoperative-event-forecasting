"""Inference helpers for loading calibrated models, thresholds, and scoring single surgical cases."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from anesthesia_aml.baselines import get_feature_list
from anesthesia_aml.evaluate import select_threshold_at_sensitivity


@dataclass
class ClinicalRiskBundle:
    hypo_model: Any
    desat_model: Any
    threshold_hypo: float
    threshold_desat: float
    feature_cols: list[str]

    def score_case(self, case_df: pd.DataFrame) -> pd.DataFrame:
        out = case_df.sort_values("prediction_time_s").copy().reset_index(drop=True)
        out["minutes"] = out["prediction_time_s"] / 60.0
        out["risk_hypo"] = self.hypo_model.predict_proba(out[self.feature_cols])[:, 1]
        out["risk_desat"] = self.desat_model.predict_proba(out[self.feature_cols])[:, 1]
        out["alert_hypo"] = (out["risk_hypo"] >= self.threshold_hypo).astype(int)
        out["alert_desat"] = (out["risk_desat"] >= self.threshold_desat).astype(int)
        return out


def load_clinical_bundle(
    models_dir: Path,
    val_df: pd.DataFrame,
    target_sensitivity: float = 0.80,
) -> ClinicalRiskBundle:
    """Load calibrated XGBoost models and compute validation-set operating thresholds."""
    feature_cols = get_feature_list(val_df)
    hypo_model = joblib.load(models_dir / "xgboost_hypotension.joblib")
    desat_model = joblib.load(models_dir / "xgboost_desaturation.joblib")

    val_hypo_scores = hypo_model.predict_proba(val_df[feature_cols])[:, 1]
    val_desat_scores = desat_model.predict_proba(val_df[feature_cols])[:, 1]

    th_hypo = select_threshold_at_sensitivity(
        val_df["hypotension"].to_numpy(), val_hypo_scores, target_sensitivity
    )
    th_desat = select_threshold_at_sensitivity(
        val_df["desaturation"].to_numpy(), val_desat_scores, target_sensitivity
    )
    return ClinicalRiskBundle(
        hypo_model=hypo_model,
        desat_model=desat_model,
        threshold_hypo=float(th_hypo),
        threshold_desat=float(th_desat),
        feature_cols=feature_cols,
    ) 