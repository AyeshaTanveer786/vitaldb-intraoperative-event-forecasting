"""Run doctor-in-the-loop continual learning simulation across chronological test blocks."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from anesthesia_aml.baselines import get_feature_list
from anesthesia_aml.config import load_config
from anesthesia_aml.evaluate import select_threshold_at_sensitivity
from anesthesia_aml.feedback import simulate_continual_adaptation

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run continual learning simulation.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--design", choices=["A", "B"], default="B")
    args = parser.parse_args()

    config = load_config(args.config)
    stride = int(config["windows"]["stride_seconds"])
    seed = int(config["project"]["seed"])
    processed_dir = Path(config["paths"]["processed"])

    df = pd.read_parquet(processed_dir / f"windows_design_{args.design.lower()}.parquet")
    feature_cols = get_feature_list(df)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "validation"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    models_dir = Path("models") / f"design_{args.design.lower()}"
    out_dir = Path("reports/tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[pd.DataFrame] = []
    for target in ("hypotension", "desaturation"):
        cal_model = joblib.load(models_dir / f"xgboost_{target}.joblib")
        val_scores = cal_model.predict_proba(val_df[feature_cols])[:, 1]
        test_scores = cal_model.predict_proba(test_df[feature_cols])[:, 1]
        init_thresh = select_threshold_at_sensitivity(val_df[target].to_numpy(), val_scores, 0.80)

        res_df = simulate_continual_adaptation(
            train_df=train_df,
            test_df=test_df,
            feature_cols=feature_cols,
            target=target,
            base_test_scores=test_scores,
            initial_threshold=init_thresh,
            stride_seconds=stride,
            seed=seed,
        )
        all_results.append(res_df)
        print(f"\n=== Continual Learning Summary ({target}) ===")
        print(
            res_df.groupby("strategy")[
                ["pr_auc", "roc_auc", "event_recall", "alarm_precision", "false_alarms_per_hr"]
            ]
            .mean()
            .round(4)
            .to_string()
        )

    final_df = pd.concat(all_results, ignore_index=True)
    final_df.to_csv(out_dir / f"continual_learning_design_{args.design.lower()}.csv", index=False)
    print(f"\nSaved continual learning results to {out_dir / f'continual_learning_design_{args.design.lower()}.csv'}")


if __name__ == "__main__":
    main()