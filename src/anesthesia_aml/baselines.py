"""Baseline models: clinical persistence rule, Logistic Regression, Random Forest, and XGBoost."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from anesthesia_aml.windows import METADATA_COLUMNS

EXCLUDED_COLS = METADATA_COLUMNS | {"split"}
CATEGORICAL_COLS = ["static_sex", "static_surgery_type", "static_anesthesia_type"]


def get_feature_list(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in EXCLUDED_COLS]


def build_preprocessor(feature_cols: list[str], scale_numeric: bool = False) -> ColumnTransformer:
    cat_cols = [c for c in CATEGORICAL_COLS if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def persistence_scores(df: pd.DataFrame, target: str) -> np.ndarray:
    """Rule-based clinical persistence score: proximity of latest vital reading to event threshold."""
    if target == "hypotension":
        last_val = df["MAP_last"].fillna(80.0).to_numpy(dtype=float)
        # Higher risk as MAP approaches or drops toward 65 mmHg
        margin = np.maximum(last_val - 65.0, 0.5)
        return 1.0 / (1.0 + margin)
    if target == "desaturation":
        last_val = df["SpO2_last"].fillna(98.0).to_numpy(dtype=float)
        # Higher risk as SpO2 approaches or drops toward 90%
        margin = np.maximum(last_val - 90.0, 0.2)
        return 1.0 / (1.0 + margin)
    raise ValueError(f"Unsupported target: {target}")


def train_tabular_baseline(
    model_name: str,
    train_df: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    seed: int = 42,
) -> Pipeline:
    """Fit a scikit-learn Pipeline (preprocessor + classifier) for one target."""
    X_train = train_df[feature_cols]
    y_train = train_df[target].to_numpy(dtype=int)

    n_pos = max(int(y_train.sum()), 1)
    n_neg = max(int((y_train == 0).sum()), 1)
    pos_weight = n_neg / n_pos

    if model_name == "logistic_regression":
        pre = build_preprocessor(feature_cols, scale_numeric=True)
        clf = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    elif model_name == "random_forest":
        pre = build_preprocessor(feature_cols, scale_numeric=False)
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
    elif model_name == "xgboost":
        pre = build_preprocessor(feature_cols, scale_numeric=False)
        clf = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",
            random_state=seed,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown baseline model: {model_name}")

    pipe = Pipeline(steps=[("preprocessor", pre), ("classifier", clf)])
    pipe.fit(X_train, y_train)
    return pipe