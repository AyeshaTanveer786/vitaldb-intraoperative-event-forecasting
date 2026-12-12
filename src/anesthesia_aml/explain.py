"""SHAP global & local explainability and clinical error analysis for tree pipelines."""
from __future__ import annotations

from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from pathlib import Path


def _unwrap_tree_pipeline(calibrated_model: Any) -> tuple[Any, Any]:
    """Extract the fitted ColumnTransformer and underlying tree estimator from CalibratedClassifierCV."""
    if hasattr(calibrated_model, "calibrated_classifiers_"):
        base_pipe = calibrated_model.calibrated_classifiers_[0].estimator
    else:
        base_pipe = calibrated_model
    preprocessor = base_pipe.named_steps["preprocessor"]
    classifier = base_pipe.named_steps["classifier"]
    return preprocessor, classifier


def _clean_feature_names(raw_names: list[str]) -> list[str]:
    cleaned: list[str] = []
    for name in raw_names:
        name = name.replace("num__", "").replace("cat__", "")
        cleaned.append(name)
    return cleaned


class ModelExplainer:
    """Wrapper around SHAP TreeExplainer for calibrated sklearn + XGBoost pipelines."""

    def __init__(self, model_path: Path, feature_cols: list[str]) -> None:
        calibrated = joblib.load(model_path)
        self.preprocessor, self.classifier = _unwrap_tree_pipeline(calibrated)
        self.feature_cols = feature_cols
        self.feature_names = _clean_feature_names(
            list(self.preprocessor.get_feature_names_out())
        )
        self.explainer = shap.TreeExplainer(self.classifier)

    def shap_values_for_df(self, df: pd.DataFrame) -> np.ndarray:
        X_trans = self.preprocessor.transform(df[self.feature_cols])
        vals = self.explainer.shap_values(X_trans)
        if isinstance(vals, list):
            vals = vals[1]
        return np.asarray(vals, dtype=float)

    def global_importance(self, sample_df: pd.DataFrame, top_k: int = 15) -> pd.DataFrame:
        shap_vals = self.shap_values_for_df(sample_df)
        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        imp = pd.DataFrame(
            {"feature": self.feature_names, "mean_abs_shap": mean_abs}
        ).sort_values("mean_abs_shap", ascending=False)
        return imp.head(top_k).reset_index(drop=True)

    def explain_single_row(self, row_df: pd.DataFrame, top_k: int = 6) -> pd.DataFrame:
        """Return top positive/negative feature drivers for a single prediction window."""
        shap_row = self.shap_values_for_df(row_df)[0]
        X_trans = self.preprocessor.transform(row_df[self.feature_cols])[0]
        df_local = pd.DataFrame(
            {
                "feature": self.feature_names,
                "transformed_value": X_trans,
                "shap_impact": shap_row,
                "abs_impact": np.abs(shap_row),
            }
        ).sort_values("abs_impact", ascending=False)
        return df_local.head(top_k).drop(columns=["abs_impact"]).reset_index(drop=True)


def save_shap_bar_plot(imp_df: pd.DataFrame, title: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = imp_df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(plot_df["feature"], plot_df["mean_abs_shap"], color="#2b6cb0")
    ax.set_xlabel("Mean |SHAP value| (log-odds impact)")
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def summarize_error_buckets(
    test_df: pd.DataFrame,
    y_col: str,
    score_col: str,
    threshold: float,
) -> pd.DataFrame:
    """Compare physiological characteristics across TP, FP, FN, and TN test windows."""
    y_true = test_df[y_col].to_numpy(dtype=int)
    y_pred = (test_df[score_col].to_numpy(dtype=float) >= threshold).astype(int)

    bucket = np.full(len(test_df), "TN", dtype=object)
    bucket[(y_true == 1) & (y_pred == 1)] = "TP (Caught Event)"
    bucket[(y_true == 0) & (y_pred == 1)] = "FP (False Alarm)"
    bucket[(y_true == 1) & (y_pred == 0)] = "FN (Missed Event)"

    analysis_cols = [
        c
        for c in ["MAP_last", "MAP_min", "MAP_slope", "HR_last", "SpO2_last", "SpO2_min", "static_age"]
        if c in test_df.columns
    ]
    tmp = test_df[analysis_cols].copy()
    tmp["outcome_bucket"] = bucket
    grouped = tmp.groupby("outcome_bucket")[analysis_cols].agg(["count", "mean"]).round(3)
    grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
    return grouped.reset_index()