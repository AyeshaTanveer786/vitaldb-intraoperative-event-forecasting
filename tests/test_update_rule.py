"""Unit tests for doctor-in-the-loop FeedbackStore and continual adaptation update rules."""
from __future__ import annotations

import numpy as np
import pandas as pd

from anesthesia_aml.feedback import FeedbackStore, simulate_continual_adaptation


def test_feedback_store_records_and_exports() -> None:
    store = FeedbackStore()
    store.record("101", 300.0, "hypotension", 0.42, 1)
    store.record("101", 600.0, "desaturation", 0.08, 0)

    df = store.to_dataframe()
    assert len(df) == 2
    assert list(df["clinician_label"]) == [1, 0]
    assert list(df["target"]) == ["hypotension", "desaturation"]


def test_continual_adaptation_produces_all_four_strategies() -> None:
    rng = np.random.default_rng(7)
    n_train, n_test = 400, 400

    def _make_split(n: int, case_prefix: str) -> pd.DataFrame:
        cases = [f"{case_prefix}_{i // 20}" for i in range(n)]
        times = [(i % 20) * 60.0 for i in range(n)]
        map_last = rng.normal(75.0, 10.0, size=n)
        spo2_last = rng.normal(98.0, 1.5, size=n)
        hypo = (map_last < 68.0).astype(int)
        return pd.DataFrame(
            {
                "case_id": cases,
                "prediction_time_s": times,
                "MAP_last": map_last,
                "SpO2_last": spo2_last,
                "static_sex": rng.choice(["M", "F"], size=n),
                "hypotension": hypo,
            }
        )

    train_df = _make_split(n_train, "tr")
    test_df = _make_split(n_test, "te")
    base_scores = np.clip((85.0 - test_df["MAP_last"].to_numpy()) / 40.0, 0.01, 0.99)

    res = simulate_continual_adaptation(
        train_df=train_df,
        test_df=test_df,
        feature_cols=["MAP_last", "SpO2_last", "static_sex"],
        target="hypotension",
        base_test_scores=base_scores,
        initial_threshold=0.35,
        stride_seconds=60,
        seed=7,
    )

    assert set(res["strategy"].unique()) == {
        "1_static_model",
        "2_threshold_only_adapt",
        "3_naive_online_no_replay",
        "4_experience_replay_cl",
    }
    assert len(res) == 16  # 4 blocks x 4 strategies
    assert res["threshold_used"].notna().all()