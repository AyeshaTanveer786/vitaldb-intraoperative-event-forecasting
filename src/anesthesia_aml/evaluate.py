"""Evaluation metrics, validation threshold selection, and case-clustered bootstrap CIs."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def select_threshold_at_sensitivity(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_sensitivity: float = 0.80,
) -> float:
    """Choose the highest probability threshold achieving at least target_sensitivity on validation."""
    pos_scores = y_score[y_true == 1]
    if pos_scores.size == 0:
        return 0.5
    # To catch >= target_sensitivity of positives, threshold is the (1 - target_sensitivity) quantile
    quantile = max(0.0, min(1.0, 1.0 - target_sensitivity))
    return float(np.quantile(pos_scores, quantile))


def compute_point_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    stride_seconds: int = 60,
) -> dict[str, float]:
    """Compute discrimination, calibration, and clinical operating-point metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)

    total_hours = (len(y_true) * stride_seconds) / 3600.0
    false_alarms_per_hour = fp / max(total_hours, 1e-6)

    has_both_classes = len(np.unique(y_true)) > 1
    pr_auc = float(average_precision_score(y_true, y_score)) if has_both_classes else float("nan")
    roc_auc = float(roc_auc_score(y_true, y_score)) if has_both_classes else float("nan")
    brier = float(brier_score_loss(y_true, np.clip(y_score, 0.0, 1.0)))

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier": brier,
        "threshold": float(threshold),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "false_alarms_per_hour": float(false_alarms_per_hour),
    }


def cluster_bootstrap_metrics(
    frame: pd.DataFrame,
    y_true_col: str,
    y_score_col: str,
    threshold: float,
    cluster_col: str = "case_id",
    n_boot: int = 500,
    seed: int = 42,
    stride_seconds: int = 60,
) -> dict[str, Any]:
    """Compute point estimates and 95% case-clustered bootstrap confidence intervals."""
    point = compute_point_metrics(
        frame[y_true_col].to_numpy(),
        frame[y_score_col].to_numpy(),
        threshold=threshold,
        stride_seconds=stride_seconds,
    )

    clusters = frame[cluster_col].unique()
    n_clusters = len(clusters)
    grouped = {cid: grp for cid, grp in frame.groupby(cluster_col, sort=False)}
    rng = np.random.default_rng(seed)

    boot_records: list[dict[str, float]] = []
    for _ in range(n_boot):
        sampled_ids = rng.choice(clusters, size=n_clusters, replace=True)
        boot_df = pd.concat([grouped[cid] for cid in sampled_ids], ignore_index=True)
        y_t = boot_df[y_true_col].to_numpy()
        if len(np.unique(y_t)) < 2:
            continue
        boot_records.append(
            compute_point_metrics(
                y_t,
                boot_df[y_score_col].to_numpy(),
                threshold=threshold,
                stride_seconds=stride_seconds,
            )
        )

    summary: dict[str, Any] = {}
    boot_df_metrics = pd.DataFrame(boot_records)
    for metric, val in point.items():
        summary[metric] = round(val, 4)
        if not boot_df_metrics.empty and metric in boot_df_metrics:
            low = float(np.nanpercentile(boot_df_metrics[metric], 2.5))
            high = float(np.nanpercentile(boot_df_metrics[metric], 97.5))
            summary[f"{metric}_ci95"] = f"[{low:.4f}, {high:.4f}]"
    return summary