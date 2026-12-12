"""Generate global SHAP feature importances, plots, and error analysis on test set."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from anesthesia_aml.baselines import get_feature_list
from anesthesia_aml.config import load_config
from anesthesia_aml.evaluate import select_threshold_at_sensitivity
from anesthesia_aml.explain import (
    ModelExplainer,
    save_shap_bar_plot,
    summarize_error_buckets,
)

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SHAP explainability and error analysis.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--design", choices=["A", "B"], default="B")
    parser.add_argument("--sample-size", type=int, default=2000)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config["project"]["seed"])
    processed_dir = Path(config["paths"]["processed"])
    df = pd.read_parquet(processed_dir / f"windows_design_{args.design.lower()}.parquet")
    feature_cols = get_feature_list(df)

    val_df = df[df["split"] == "validation"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    sample_df = test_df.sample(n=min(args.sample_size, len(test_df)), random_state=seed)

    models_dir = Path("models") / f"design_{args.design.lower()}"
    tables_dir = Path("reports/tables")
    figs_dir = Path("reports/figures")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    all_shap_rows: list[pd.DataFrame] = []
    all_error_rows: list[pd.DataFrame] = []

    for target in ("hypotension", "desaturation"):
        model_path = models_dir / f"xgboost_{target}.joblib"
        print(f"Computing SHAP values for {target} ({model_path})...")
        explainer = ModelExplainer(model_path, feature_cols)
        imp_df = explainer.global_importance(sample_df, top_k=15)
        imp_df.insert(0, "target", target)
        all_shap_rows.append(imp_df)

        save_shap_bar_plot(
            imp_df,
            title=f"Top 15 SHAP Drivers — {target.capitalize()} (Design {args.design})",
            out_path=figs_dir / f"shap_{target}_design_{args.design.lower()}.png",
        )
        print(imp_df.head(8).to_string(index=False))

        cal_model = joblib.load(model_path)
        val_scores = cal_model.predict_proba(val_df[feature_cols])[:, 1]
        test_scores = cal_model.predict_proba(test_df[feature_cols])[:, 1]
        thresh = select_threshold_at_sensitivity(val_df[target].to_numpy(), val_scores, 0.80)

        err_df = summarize_error_buckets(
            test_df.assign(score=test_scores), target, "score", thresh
        )
        err_df.insert(0, "target", target)
        all_error_rows.append(err_df)

    pd.concat(all_shap_rows, ignore_index=True).to_csv(
        tables_dir / f"shap_top_features_design_{args.design.lower()}.csv", index=False
    )
    pd.concat(all_error_rows, ignore_index=True).to_csv(
        tables_dir / f"error_analysis_design_{args.design.lower()}.csv", index=False
    )
    print("\nSaved SHAP tables, plots (reports/figures/), and error analysis!")


if __name__ == "__main__":
    main()