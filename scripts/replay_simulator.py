"""CLI replay simulator: streams a held-out test surgery minute-by-minute and logs alerts."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from anesthesia_aml.config import load_config
from anesthesia_aml.explain import ModelExplainer
from anesthesia_aml.predict import load_clinical_bundle

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a held-out surgery case in the terminal.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--design", choices=["A", "B"], default="B")
    parser.add_argument("--case-id", type=str, default=None, help="Optional test case_id to replay")
    args = parser.parse_args()

    config = load_config(args.config)
    processed_dir = Path(config["paths"]["processed"])
    df = pd.read_parquet(processed_dir / f"windows_design_{args.design.lower()}.parquet")

    val_df = df[df["split"] == "validation"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    models_dir = Path("models") / f"design_{args.design.lower()}"
    bundle = load_clinical_bundle(models_dir, val_df)

    if args.case_id is None:
        event_cases = test_df[test_df["hypotension"] == 1]["case_id"].unique()
        case_id = str(event_cases[0]) if len(event_cases) > 0 else str(test_df["case_id"].iloc[0])
    else:
        case_id = str(args.case_id)

    case_df = test_df[test_df["case_id"].astype(str) == case_id]
    if case_df.empty:
        raise ValueError(f"Case ID {case_id} not found in test split.")

    scored = bundle.score_case(case_df)
    print(f"\n=== Intraoperative Replay: Case {case_id} (Design {args.design}) ===")
    print(
        f"Thresholds -> Hypotension: {bundle.threshold_hypo:.4f} | Desaturation: {bundle.threshold_desat:.4f}\n"
    )

    cols_to_show = [
        "minutes",
        "MAP_last",
        "SpO2_last",
        "risk_hypo",
        "alert_hypo",
        "hypotension",
        "risk_desat",
        "alert_desat",
        "desaturation",
    ]
    print(scored[cols_to_show].head(25).round(3).to_string(index=False))

    alerts = scored[(scored["alert_hypo"] == 1) | (scored["alert_desat"] == 1)]
    if not alerts.empty:
        first_alert = alerts.iloc[[0]]
        exp_hypo = ModelExplainer(models_dir / "xgboost_hypotension.joblib", bundle.feature_cols)
        print(f"\n--- Top SHAP Drivers at First Alert (Minute {first_alert['minutes'].iloc[0]:.1f}) ---")
        print(exp_hypo.explain_single_row(first_alert, top_k=5).round(4).to_string(index=False))


if __name__ == "__main__":
    main()