"""Tests for event detection, cleaning and coverage (the label logic)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from anesthesia_aml.preprocessing import (
    clean_and_resample,
    coverage_fraction,
    event_in_interval,
)

STEP = 2  # seconds per sample, as in config.yaml


def make_signals(map_values, spo2_values=None, start=0.0):
    """Regular 2-second signals starting at `start` seconds."""
    n = len(map_values)
    if spo2_values is None:
        spo2_values = [98.0] * n
    return pd.DataFrame(
        {
            "timestamp_s": start + np.arange(n, dtype=float) * STEP,
            "MAP": np.asarray(map_values, dtype=float),
            "SpO2": np.asarray(spo2_values, dtype=float),
        }
    )


def hypotension(signals, start_s=0.0, end_s=10_000.0):
    return event_in_interval(
        signals, "MAP", start_s, end_s,
        threshold=65, minimum_duration_seconds=60, interval_seconds=STEP,
    )


def test_run_of_exactly_60_seconds_is_an_event():
    # 30 samples x 2 s = 60 s below 65
    signals = make_signals([80] * 10 + [60] * 30 + [80] * 10)
    assert hypotension(signals)


def test_run_one_sample_short_is_not_an_event():
    # 29 samples x 2 s = 58 s
    signals = make_signals([80] * 10 + [60] * 29 + [80] * 10)
    assert not hypotension(signals)


def test_value_equal_to_threshold_is_not_below_it():
    signals = make_signals([65] * 100)
    assert not hypotension(signals)


def test_missing_sample_breaks_the_run():
    # 20 low + 1 missing + 20 low: neither part reaches 30 samples
    signals = make_signals([60] * 20 + [np.nan] + [60] * 20)
    assert not hypotension(signals)


def test_gap_in_timestamps_breaks_the_run():
    first = make_signals([60] * 20)
    second = make_signals([60] * 20, start=500.0)  # 460 s later
    signals = pd.concat([first, second], ignore_index=True)
    assert not hypotension(signals)


def test_interval_is_half_open_at_the_end():
    # The low run sits at t >= 100 s; the interval ends exactly at 100 s.
    signals = make_signals([80] * 50 + [60] * 40)
    assert not hypotension(signals, start_s=0.0, end_s=100.0)
    assert hypotension(signals, start_s=0.0, end_s=200.0)


def test_event_before_interval_start_is_ignored():
    signals = make_signals([60] * 40 + [80] * 60)  # low for the first 80 s
    assert not hypotension(signals, start_s=100.0, end_s=200.0)


def test_desaturation_needs_30_seconds_below_90():
    ok = make_signals([80] * 40, [85] * 15 + [98] * 25)   # 15 x 2 s = 30 s
    short = make_signals([80] * 40, [85] * 14 + [98] * 26)  # 28 s
    run = lambda s: event_in_interval(  # noqa: E731
        s, "SpO2", 0.0, 1000.0, threshold=90,
        minimum_duration_seconds=30, interval_seconds=STEP,
    )
    assert run(ok)
    assert not run(short)


def test_out_of_range_values_become_missing_not_events():
    raw = make_signals([80] * 5 + [5] * 40 + [80] * 5)  # MAP 5 is impossible
    cleaned = clean_and_resample(raw, {"MAP": [20, 200], "SpO2": [50, 100]}, STEP)
    assert cleaned["MAP"].iloc[5:45].isna().all()
    assert not hypotension(cleaned)


def test_cleaning_removes_duplicate_timestamps():
    raw = make_signals([80] * 10)
    raw = pd.concat([raw, raw.iloc[[3]]], ignore_index=True)
    cleaned = clean_and_resample(raw, {"MAP": [20, 200], "SpO2": [50, 100]}, STEP)
    assert cleaned["timestamp_s"].is_unique


def test_cleaning_does_not_fill_gaps():
    first = make_signals([80] * 10)
    second = make_signals([80] * 10, start=100.0)
    raw = pd.concat([first, second], ignore_index=True)
    cleaned = clean_and_resample(raw, {"MAP": [20, 200], "SpO2": [50, 100]}, STEP)
    gap = cleaned[(cleaned["timestamp_s"] >= 24) & (cleaned["timestamp_s"] < 100)]
    assert len(gap) > 0
    assert gap["MAP"].isna().all()


def test_cleaning_requires_map_and_spo2():
    with pytest.raises(ValueError):
        clean_and_resample(pd.DataFrame({"timestamp_s": [0.0], "MAP": [80.0]}), {}, STEP)


def test_coverage_fraction():
    values = pd.Series([1.0, np.nan, 3.0, np.nan])
    assert coverage_fraction(values, 4) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        coverage_fraction(values, 0)