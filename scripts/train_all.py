"""Train and evaluate baseline models with calibration, alarm-episode metrics, and bootstrap CIs."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from anesthesia_aml.alarms import alarm_episode_metrics
from anesthesia_aml.baselines import (
    build_preprocessor,
    get_feature_list,
    persistence_scores,
)
from anesthesia_aml.config import load_config
from anesthesia_aml.evaluate import (
    cluster_bootstrap_metrics,
    select_threshold_at_sensitivity,
)

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def _fit_calibrated_baseline(
    model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    seed: int = 42,
) -> tuple[Pipeline, CalibratedClassifierCV]:
    """Fit base classifier on train_df, then calibrate probabilities on val_df."""
    X_train = train_df[feature_cols]
    y_train = train_df[target].to_numpy(dtype=int)
    X_val = val_df[feature_cols]
    y_val = val_df[target].to_numpy(dtype=int)

    n_pos = max(int(y_train.sum()), 1)
    n_neg = max(int((y_train == 0).sum()), 1)
    raw_ratio = n_neg / n_pos
    is_rare = target == "desaturation"

    if model_name == "logistic_regression":
        pre = build_preprocessor(feature_cols, scale_numeric=True)
        clf = LogisticRegression(
            C=0.2 if is_rare else 1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    elif model_name == "random_forest":
        pre = build_preprocessor(feature_cols, scale_numeric=False)
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=6 if is_rare else 12,
            min_samples_leaf=50 if is_rare else 20,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
    elif model_name == "xgboost":
        pre = build_preprocessor(feature_cols, scale_numeric=False)
        clf = XGBClassifier(
            n_estimators=120 if is_rare else 300,
            max_depth=3 if is_rare else 5,
            learning_rate=0.03 if is_rare else 0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=25 if is_rare else 5,
            scale_pos_weight=min(raw_ratio, 50.0) if is_rare else raw_ratio,
            eval_metric="aucpr",
            random_state=seed,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown baseline model: {model_name}")

    base_pipe = Pipeline(steps=[("preprocessor", pre), ("classifier", clf)])
    base_pipe.fit(X_train, y_train)

    calibrated = CalibratedClassifierCV(estimator=base_pipe, method="isotonic", cv="prefit")
    calibrated.fit(X_val, y_val)
    return base_pipe, calibrated


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Anesthesia AML models.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--design", choices=["A", "B"], default="B")
    parser.add_argument("--n-boot", type=int, default=300)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config["project"]["seed"])
    stride = int(config["windows"]["stride_seconds"])
    processed_dir = Path(config["paths"]["processed"])
    parquet_file = processed_dir / f"windows_design_{args.design.lower()}.parquet"

    print(f"Loading {parquet_file}...")
    df = pd.read_parquet(parquet_file)
    feature_cols = get_feature_list(df)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "validation"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    models_dir = Path("models") / f"design_{args.design.lower()}"
    models_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for target in ("hypotension", "desaturation"):
        prevalence = float(test_df[target].mean())
        print(f"\n=== Target: {target.upper()} (Design {args.design}, prevalence={prevalence:.5f}) ===")

        # 1. Clinical Persistence Baseline
        val_pers = persistence_scores(val_df, target)
        test_pers = persistence_scores(test_df, target)
        thresh = select_threshold_at_sensitivity(
            val_df[target].to_numpy(), val_pers, target_sensitivity=0.80
        )
        eval_frame = test_df[["case_id", "prediction_time_s", target]].copy()
        eval_frame["score"] = test_pers
        metrics = cluster_bootstrap_metrics(
            eval_frame, target, "score", thresh, n_boot=args.n_boot, seed=seed, stride_seconds=stride
        )
        alarms = alarm_episode_metrics(eval_frame, target, "score", thresh, stride_seconds=stride)
        results.append(
            {
                "design": args.design,
                "target": target,
                "prevalence": round(prevalence, 5),
                "model": "persistence",
                **metrics,
                **{f"alarm_{k}": round(v, 4) for k, v in alarms.items()},
            }
        )
        print(
            f"  persistence       -> PR-AUC: {metrics['pr_auc']} {metrics.get('pr_auc_ci95', '')} "
            f"| ROC-AUC: {metrics['roc_auc']} | FA/case: {alarms['false_alarms_per_case']:.2f} "
            f"| EventRecall: {alarms['event_recall']:.3f}"
        )

        # 2. Calibrated Tabular ML Baselines
        for model_name in ("logistic_regression", "random_forest", "xgboost"):
            print(f"  Training {model_name}...")
            _, cal_model = _fit_calibrated_baseline(
                model_name, train_df, val_df, feature_cols, target, seed=seed
            )
            joblib.dump(cal_model, models_dir / f"{model_name}_{target}.joblib")

            val_scores = cal_model.predict_proba(val_df[feature_cols])[:, 1]
            test_scores = cal_model.predict_proba(test_df[feature_cols])[:, 1]
            thresh = select_threshold_at_sensitivity(
                val_df[target].to_numpy(), val_scores, target_sensitivity=0.80
            )
            eval_frame = test_df[["case_id", "prediction_time_s", target]].copy()
            eval_frame["score"] = test_scores
            metrics = cluster_bootstrap_metrics(
                eval_frame, target, "score", thresh, n_boot=args.n_boot, seed=seed, stride_seconds=stride
            )
            alarms = alarm_episode_metrics(eval_frame, target, "score", thresh, stride_seconds=stride)
            results.append(
                {
                    "design": args.design,
                    "target": target,
                    "prevalence": round(prevalence, 5),
                    "model": model_name,
                    **metrics,
                    **{f"alarm_{k}": round(v, 4) for k, v in alarms.items()},
                }
            )
            print(
                f"  {model_name:<18}-> PR-AUC: {metrics['pr_auc']} {metrics.get('pr_auc_ci95', '')} "
                f"| ROC-AUC: {metrics['roc_auc']} | FA/case: {alarms['false_alarms_per_case']:.2f} "
                f"| EventRecall: {alarms['event_recall']:.3f}"
            )

    out_dir = Path("reports/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(results)
    out_path = out_dir / f"baselines_design_{args.design.lower()}.csv"
    summary.to_csv(out_path, index=False)
    print(f"\nSaved calibrated baseline benchmark table to {out_path}")
    cols = [
        "target",
        "prevalence",
        "model",
        "pr_auc",
        "pr_auc_ci95",
        "roc_auc",
        "brier",
        "alarm_false_alarms_per_case",
        "alarm_false_alarms_per_hour",
        "alarm_event_recall",
    ]
    print(summary[cols].to_string(index=False))


if __name__ == "__main__":
    main()