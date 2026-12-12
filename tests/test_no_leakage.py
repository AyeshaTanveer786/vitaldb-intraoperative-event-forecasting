"""Tests verifying zero temporal or static feature leakage."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from anesthesia_aml.windows import build_case_windows, feature_columns

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def _synthetic_case(n_minutes: int = 60, step: int = 2) -> pd.DataFrame:
    n_samples = (n_minutes * 60) // step
    timestamps = np.arange(n_samples, dtype=float) * step
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "timestamp_s": timestamps,
            "MAP": rng.normal(82.0, 4.0, size=n_samples),
            "SpO2": np.clip(rng.normal(98.0, 0.8, size=n_samples), 94.0, 100.0),
            "HR": rng.normal(72.0, 5.0, size=n_samples),
        }
    )


def test_future_signal_mutation_does_not_change_past_features():
    """Modifying signals at or after t_cutoff must not alter any feature for prediction_time <= t_cutoff."""
    base_signals = _synthetic_case(n_minutes=60)
    mutated_signals = base_signals.copy()

    cutoff_s = 1800.0  # 30-minute mark
    future_mask = mutated_signals["timestamp_s"] >= cutoff_s
    mutated_signals.loc[future_mask, "MAP"] = 35.0
    mutated_signals.loc[future_mask, "SpO2"] = 60.0
    mutated_signals.loc[future_mask, "HR"] = 180.0

    base_windows = build_case_windows(
        base_signals,
        case_id="case_1",
        anesthesia_start_s=0.0,
        anesthesia_end_s=3600.0,
        config_path=CONFIG_PATH,
        design="A",
    )
    mutated_windows = build_case_windows(
        mutated_signals,
        case_id="case_1",
        anesthesia_start_s=0.0,
        anesthesia_end_s=3600.0,
        config_path=CONFIG_PATH,
        design="A",
    )

    early_base = base_windows[base_windows["prediction_time_s"] <= cutoff_s].reset_index(drop=True)
    early_mutated = mutated_windows[mutated_windows["prediction_time_s"] <= cutoff_s].reset_index(drop=True)

    assert len(early_base) > 0
    assert len(early_base) == len(early_mutated)

    feat_cols = feature_columns(early_base)
    pd.testing.assert_frame_equal(early_base[feat_cols], early_mutated[feat_cols])


def test_design_b_excludes_ongoing_and_just_started_events():
    """Design B must exclude windows where an event is sustained OR already below threshold at prediction_time."""
    signals = _synthetic_case(n_minutes=60)

    # Inject a drop to MAP=58 starting 20 seconds before t=1500s (not yet 60s, but already < 65!)
    just_started_mask = (signals["timestamp_s"] >= 1480.0) & (signals["timestamp_s"] < 1500.0)
    signals.loc[just_started_mask, "MAP"] = 58.0

    windows_a = build_case_windows(
        signals,
        case_id="case_2",
        anesthesia_start_s=0.0,
        anesthesia_end_s=3600.0,
        config_path=CONFIG_PATH,
        design="A",
    )
    windows_b = build_case_windows(
        signals,
        case_id="case_2",
        anesthesia_start_s=0.0,
        anesthesia_end_s=3600.0,
        config_path=CONFIG_PATH,
        design="B",
    )

    assert 1500.0 in set(windows_a["prediction_time_s"])
    assert 1500.0 not in set(windows_b["prediction_time_s"])


def test_disallowed_static_features_are_stripped():
    """Post-operative or unapproved static fields must never appear in feature_columns."""
    signals = _synthetic_case(n_minutes=45)
    windows = build_case_windows(
        signals,
        case_id="case_3",
        anesthesia_start_s=0.0,
        anesthesia_end_s=2700.0,
        config_path=CONFIG_PATH,
        design="B",
        static_features={
            "age": 55,
            "sex": "F",
            "icu_days": 4,            # post-op leakage!
            "mortality": 0,           # post-op leakage!
            "total_vasopressor": 12,  # post-op leakage!
        },
    )
    cols = set(feature_columns(windows))
    assert "static_age" in cols
    assert "static_sex" in cols
    assert "static_icu_days" not in cols
    assert "static_mortality" not in cols
    assert "static_total_vasopressor" not in cols


def test_feature_columns_never_include_labels_or_ids():
    signals = _synthetic_case(n_minutes=45)
    windows = build_case_windows(
        signals,
        case_id="case_4",
        anesthesia_start_s=0.0,
        anesthesia_end_s=2700.0,
        config_path=CONFIG_PATH,
        design="B",
    )
    cols = set(feature_columns(windows))
    forbidden = {
        "case_id",
        "patient_id",
        "prediction_time_s",
        "input_start_s",
        "outcome_end_s",
        "hypotension",
        "desaturation",
    }
    assert cols.isdisjoint(forbidden)