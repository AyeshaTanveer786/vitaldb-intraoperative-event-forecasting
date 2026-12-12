"""Doctor-in-the-loop feedback logging, threshold adaptation, and experience-replay continual learning."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from anesthesia_aml.alarms import alarm_episode_metrics
from anesthesia_aml.baselines import build_preprocessor


@dataclass
class FeedbackEvent:
    case_id: str
    prediction_time_s: float
    target: str
    predicted_score: float
    clinician_label: int  # 1 = True Alert (confirmed), 0 = False Alarm (dismissed)


@dataclass
class FeedbackStore:
    events: list[FeedbackEvent] = field(default_factory=list)

    def record(
        self,
        case_id: str,
        prediction_time_s: float,
        target: str,
        predicted_score: float,
        clinician_label: int,
    ) -> None:
        self.events.append(
            FeedbackEvent(
                case_id=str(case_id),
                prediction_time_s=float(prediction_time_s),
                target=target,
                predicted_score=float(predicted_score),
                clinician_label=int(clinician_label),
            )
        )

    def to_dataframe(self) -> pd.DataFrame:
        if not self.events:
            return pd.DataFrame(
                columns=["case_id", "prediction_time_s", "target", "predicted_score", "clinician_label"]
            )
        return pd.DataFrame([e.__dict__ for e in self.events])


def simulate_continual_adaptation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    base_test_scores: np.ndarray,
    initial_threshold: float,
    *,
    stride_seconds: int = 60,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare Static, Threshold-Only, Naive Online, and Replay Continual Learning across 4 chronological test blocks."""
    rng = np.random.default_rng(seed)

    unique_cases = np.sort(test_df["case_id"].unique())
    case_blocks = np.array_split(unique_cases, 4)

    pre = build_preprocessor(feature_cols, scale_numeric=True)
    X_train = pre.fit_transform(train_df[feature_cols])
    y_train = train_df[target].to_numpy(dtype=int)

    buf_idx = rng.choice(len(X_train), size=min(15000, len(X_train)), replace=False)
    X_replay_buf = X_train[buf_idx]
    y_replay_buf = y_train[buf_idx]

    naive_clf = SGDClassifier(loss="log_loss", alpha=1e-4, random_state=seed)
    replay_clf = SGDClassifier(loss="log_loss", alpha=1e-4, random_state=seed)

    init_idx = rng.choice(len(X_train), size=min(40000, len(X_train)), replace=False)
    naive_clf.partial_fit(X_train[init_idx], y_train[init_idx], classes=np.array([0, 1]))
    replay_clf.partial_fit(X_train[init_idx], y_train[init_idx], classes=np.array([0, 1]))

    test_with_base = test_df.copy()
    test_with_base["base_score"] = base_test_scores

    adaptive_threshold = float(initial_threshold)
    rows: list[dict[str, Any]] = []

    for block_idx, block_cases in enumerate(case_blocks, start=1):
        block_df = test_with_base[test_with_base["case_id"].isin(block_cases)].reset_index(drop=True)
        X_block = pre.transform(block_df[feature_cols])
        y_block = block_df[target].to_numpy(dtype=int)
        base_scores = block_df["base_score"].to_numpy(dtype=float)

        naive_scores = naive_clf.predict_proba(X_block)[:, 1]
        replay_scores = replay_clf.predict_proba(X_block)[:, 1]

        strategies = {
            "1_static_model": (base_scores, initial_threshold),
            "2_threshold_only_adapt": (base_scores, adaptive_threshold),
            "3_naive_online_no_replay": (naive_scores, initial_threshold),
            "4_experience_replay_cl": (replay_scores, initial_threshold),
        }

        for strat_name, (scores, thresh) in strategies.items():
            eval_frame = block_df[["case_id", "prediction_time_s", target]].copy()
            eval_frame["score"] = scores
            alarms = alarm_episode_metrics(
                eval_frame, target, "score", thresh, stride_seconds=stride_seconds
            )
            rows.append(
                {
                    "target": target,
                    "deployment_block": f"Block_{block_idx}",
                    "strategy": strat_name,
                    "threshold_used": round(thresh, 4),
                    "pr_auc": round(float(average_precision_score(y_block, scores)), 4),
                    "roc_auc": round(float(roc_auc_score(y_block, scores)), 4),
                    "event_recall": round(alarms["event_recall"], 4),
                    "alarm_precision": round(alarms["alarm_precision"], 4),
                    "false_alarms_per_hr": round(alarms["false_alarms_per_hour"], 4),
                }
            )

        fired_mask = base_scores >= adaptive_threshold
        if fired_mask.sum() >= 10:
            X_fb = X_block[fired_mask]
            y_fb = y_block[fired_mask]

            observed_precision = float(y_fb.mean())
            if observed_precision < 0.20:
                adaptive_threshold = min(initial_threshold * 1.35, adaptive_threshold + 0.02)
            elif observed_precision > 0.40:
                adaptive_threshold = max(initial_threshold * 0.75, adaptive_threshold - 0.015)

            naive_clf.partial_fit(X_fb, y_fb)

            rep_sample = rng.choice(len(X_replay_buf), size=len(X_fb), replace=True)
            X_mix = np.vstack([X_fb, X_replay_buf[rep_sample]])
            y_mix = np.concatenate([y_fb, y_replay_buf[rep_sample]])
            shuffle_p = rng.permutation(len(y_mix))
            replay_clf.partial_fit(X_mix[shuffle_p], y_mix[shuffle_p])

    return pd.DataFrame(rows)