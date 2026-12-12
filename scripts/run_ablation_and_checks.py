"""Run desaturation feature ablation and fixed-weight multi-task paired comparison."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from anesthesia_aml.baselines import build_preprocessor, get_feature_list
from anesthesia_aml.config import load_config

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def eval_xgb_subset(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
    target: str = "desaturation",
    seed: int = 42,
) -> dict[str, float]:
    pre = build_preprocessor(cols, scale_numeric=False)
    X_tr = pre.fit_transform(train_df[cols])
    y_tr = train_df[target].to_numpy(dtype=int)
    X_va = pre.transform(val_df[cols])
    y_va = val_df[target].to_numpy(dtype=int)
    X_te = pre.transform(test_df[cols])
    y_te = test_df[target].to_numpy(dtype=int)

    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    clf = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=min(pos_weight, 100.0),
        eval_metric="aucpr",
        early_stopping_rounds=25,
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    scores = clf.predict_proba(X_te)[:, 1]
    return {
        "n_features": len(cols),
        "pr_auc": round(float(average_precision_score(y_te, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, scores)), 4),
    }


def main() -> None:
    config = load_config(DEFAULT_CONFIG)
    seed = int(config["project"]["seed"])
    processed_dir = Path(config["paths"]["processed"])
    df = pd.read_parquet(processed_dir / "windows_design_b.parquet")
    all_cols = get_feature_list(df)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "validation"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    subsets = {
        "full_features": all_cols,
        "no_static_features": [c for c in all_cols if not c.startswith("static_")],
        "no_spo2_std": [c for c in all_cols if c != "SpO2_std"],
        "no_static_and_no_spo2_std": [
            c for c in all_cols if not c.startswith("static_") and c != "SpO2_std"
        ],
    }

    rows = []
    for name, cols in subsets.items():
        res = eval_xgb_subset(train_df, val_df, test_df, cols, seed=seed)
        rows.append({"ablation": name, **res})

    ab_df = pd.DataFrame(rows)
    out_dir = Path("reports/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    ab_df.to_csv(out_dir / "desaturation_ablation_design_b.csv", index=False)
    print("\n=== Desaturation Feature Ablation (Design B) ===")
    print(ab_df.to_string(index=False))


if __name__ == "__main__":
    main()