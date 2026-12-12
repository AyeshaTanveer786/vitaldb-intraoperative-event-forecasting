"""Run 5-seed Single-Task vs. Multi-Task neural network experiment with paired bootstrap tests."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from anesthesia_aml.alarms import alarm_episode_metrics
from anesthesia_aml.baselines import get_feature_list
from anesthesia_aml.config import load_config
from anesthesia_aml.evaluate import (
    cluster_bootstrap_metrics,
    select_threshold_at_sensitivity,
)
from anesthesia_aml.multitask import train_neural_model

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
SEEDS = [42, 43, 44, 45, 46]


def paired_cluster_bootstrap_diff(
    frame: pd.DataFrame,
    y_col: str,
    score_a_col: str,
    score_b_col: str,
    cluster_col: str = "case_id",
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Case-clustered bootstrap CI for PR-AUC(score_a) - PR-AUC(score_b)."""
    y_true = frame[y_col].to_numpy(dtype=int)
    diff_point = float(
        average_precision_score(y_true, frame[score_a_col])
        - average_precision_score(y_true, frame[score_b_col])
    )
    clusters = frame[cluster_col].unique()
    n_clusters = len(clusters)
    grouped = {cid: grp for cid, grp in frame.groupby(cluster_col, sort=False)}
    rng = np.random.default_rng(seed)

    diffs: list[float] = []
    for _ in range(n_boot):
        sampled = rng.choice(clusters, size=n_clusters, replace=True)
        boot = pd.concat([grouped[cid] for cid in sampled], ignore_index=True)
        yb = boot[y_col].to_numpy(dtype=int)
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(
            float(
                average_precision_score(yb, boot[score_a_col])
                - average_precision_score(yb, boot[score_b_col])
            )
        )
    low, high = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    return {
        "delta_pr_auc": round(diff_point, 4),
        "ci95": f"[{low:.4f}, {high:.4f}]",
        "significant_gain": bool(low > 0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-task vs Single-task NN experiment.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--design", choices=["A", "B"], default="B")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--n-boot", type=int, default=300)
    args = parser.parse_args()

    config = load_config(args.config)
    stride = int(config["windows"]["stride_seconds"])
    processed_dir = Path(config["paths"]["processed"])
    df = pd.read_parquet(processed_dir / f"windows_design_{args.design.lower()}.parquet")
    feature_cols = get_feature_list(df)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "validation"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    models_dir = Path("models") / f"design_{args.design.lower()}"
    models_dir.mkdir(parents=True, exist_ok=True)

    ensemble_preds: dict[str, dict[str, np.ndarray]] = {
        "single_task": {"hypotension": np.zeros(len(test_df)), "desaturation": np.zeros(len(test_df))},
        "multitask_fixed": {"hypotension": np.zeros(len(test_df)), "desaturation": np.zeros(len(test_df))},
        "multitask_learned": {"hypotension": np.zeros(len(test_df)), "desaturation": np.zeros(len(test_df))},
    }
    ensemble_val_preds: dict[str, dict[str, np.ndarray]] = {
        "single_task": {"hypotension": np.zeros(len(val_df)), "desaturation": np.zeros(len(val_df))},
        "multitask_fixed": {"hypotension": np.zeros(len(val_df)), "desaturation": np.zeros(len(val_df))},
        "multitask_learned": {"hypotension": np.zeros(len(val_df)), "desaturation": np.zeros(len(val_df))},
    }

    seed_rows: list[dict[str, Any]] = []

    for seed in SEEDS:
        print(f"\n--- Running Seed {seed} ---")
        b_hypo = train_neural_model(train_df, val_df, feature_cols, mode="single_hypo", seed=seed, epochs=args.epochs)
        b_desat = train_neural_model(train_df, val_df, feature_cols, mode="single_desat", seed=seed, epochs=args.epochs)

        st_val = {
            "hypotension": b_hypo.predict_proba(val_df, feature_cols)["hypotension"],
            "desaturation": b_desat.predict_proba(val_df, feature_cols)["desaturation"],
        }
        st_test = {
            "hypotension": b_hypo.predict_proba(test_df, feature_cols)["hypotension"],
            "desaturation": b_desat.predict_proba(test_df, feature_cols)["desaturation"],
        }

        b_fixed = train_neural_model(train_df, val_df, feature_cols, mode="multitask_fixed", seed=seed, epochs=args.epochs)
        b_learned = train_neural_model(train_df, val_df, feature_cols, mode="multitask_learned", seed=seed, epochs=args.epochs)

        if seed == SEEDS[0]:
            joblib.dump(b_learned, models_dir / "multitask_learned_seed42.joblib")

        bundles = {
            "single_task": (st_val, st_test),
            "multitask_fixed": (b_fixed.predict_proba(val_df, feature_cols), b_fixed.predict_proba(test_df, feature_cols)),
            "multitask_learned": (b_learned.predict_proba(val_df, feature_cols), b_learned.predict_proba(test_df, feature_cols)),
        }

        for model_label, (v_dict, t_dict) in bundles.items():
            for target in ("hypotension", "desaturation"):
                ensemble_val_preds[model_label][target] += v_dict[target] / len(SEEDS)
                ensemble_preds[model_label][target] += t_dict[target] / len(SEEDS)
                pr = float(average_precision_score(test_df[target], t_dict[target]))
                seed_rows.append({"seed": seed, "model": model_label, "target": target, "pr_auc": pr})

    seed_df = pd.DataFrame(seed_rows)
    out_dir = Path("reports/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_df.to_csv(out_dir / f"multitask_seeds_design_{args.design.lower()}.csv", index=False)

    print("\n=== 5-Seed Mean +/- SD PR-AUC ===")
    agg = seed_df.groupby(["target", "model"])["pr_auc"].agg(["mean", "std"]).reset_index()
    print(agg.to_string(index=False))

    summary_rows: list[dict[str, Any]] = []
    for model_label in ("single_task", "multitask_fixed", "multitask_learned"):
        for target in ("hypotension", "desaturation"):
            v_scores = ensemble_val_preds[model_label][target]
            t_scores = ensemble_preds[model_label][target]
            thresh = select_threshold_at_sensitivity(
                val_df[target].to_numpy(), v_scores, target_sensitivity=0.80
            )
            eval_frame = test_df[["case_id", "prediction_time_s", target]].copy()
            eval_frame["score"] = t_scores
            metrics = cluster_bootstrap_metrics(
                eval_frame, target, "score", thresh, n_boot=args.n_boot, stride_seconds=stride
            )
            alarms = alarm_episode_metrics(eval_frame, target, "score", thresh, stride_seconds=stride)
            summary_rows.append(
                {
                    "design": args.design,
                    "target": target,
                    "model": f"{model_label}_5seed",
                    **metrics,
                    **{f"alarm_{k}": round(v, 4) for k, v in alarms.items()},
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / f"multitask_summary_design_{args.design.lower()}.csv", index=False)

    print("\n=== Paired Case-Clustered Bootstrap PR-AUC Differences (Multi-Task Learned vs Single-Task) ===")
    for target in ("hypotension", "desaturation"):
        comp = test_df[["case_id", target]].copy()
        comp["mt_learned"] = ensemble_preds["multitask_learned"][target]
        comp["single"] = ensemble_preds["single_task"][target]
        diff = paired_cluster_bootstrap_diff(comp, target, "mt_learned", "single", n_boot=args.n_boot)
        print(f"  {target:<14} -> Delta PR-AUC: {diff['delta_pr_auc']:+.4f} {diff['ci95']} (sig={diff['significant_gain']})")


if __name__ == "__main__":
    main()