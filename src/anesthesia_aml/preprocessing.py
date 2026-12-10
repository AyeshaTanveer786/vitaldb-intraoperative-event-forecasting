from __future__ import annotations

import numpy as np
import pandas as pd


def clean_and_resample(
    signals: pd.DataFrame,
    valid_ranges: dict[str, list[float]],
    interval_seconds: int = 2,
) -> pd.DataFrame:
    """Clean duplicates/ranges and aggregate onto a fixed grid.

    Missing samples remain missing. In particular, this function never
    interpolates label signals across gaps.
    """
    required = {"timestamp_s", "MAP", "SpO2"}
    missing_columns = required - set(signals.columns)
    if missing_columns:
        raise ValueError(f"Missing required signal columns: {sorted(missing_columns)}")
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")

    frame = signals.copy()
    frame["timestamp_s"] = pd.to_numeric(frame["timestamp_s"], errors="coerce")
    frame = frame.dropna(subset=["timestamp_s"])
    frame = frame.sort_values("timestamp_s").drop_duplicates(
        subset=["timestamp_s"], keep="last"
    )
    frame = frame.set_index(pd.to_timedelta(frame["timestamp_s"], unit="s"))
    frame = frame.drop(columns=["timestamp_s"])

    for signal, bounds in valid_ranges.items():
        if signal in frame:
            low, high = bounds
            values = pd.to_numeric(frame[signal], errors="coerce")
            frame[signal] = values.where(values.between(low, high))
    for signal in frame.columns:
        frame[signal] = pd.to_numeric(frame[signal], errors="coerce")

    resampled = frame.resample(f"{interval_seconds}s", origin="start_day").median()
    resampled.index.name = "timestamp"
    result = resampled.reset_index()
    result["timestamp_s"] = result.pop("timestamp").dt.total_seconds()
    return result[["timestamp_s", *resampled.columns]]


def coverage_fraction(values: pd.Series, expected_samples: int) -> float:
    if expected_samples <= 0:
        raise ValueError("expected_samples must be positive")
    return float(values.notna().sum() / expected_samples)


def _event_present(
    times: np.ndarray,
    values: np.ndarray,
    *,
    threshold: float,
    minimum_duration_seconds: int,
    interval_seconds: int,
) -> bool:
    """Check for a threshold run; missing samples and long gaps break a run."""
    run_samples = 0
    previous_time: float | None = None
    for timestamp, value in zip(times, values, strict=True):
        valid_event_sample = np.isfinite(value) and value < threshold
        contiguous = (
            previous_time is not None
            and timestamp - previous_time <= interval_seconds + 1e-6
        )
        if valid_event_sample:
            run_samples = run_samples + 1 if contiguous else 1
            if run_samples * interval_seconds >= minimum_duration_seconds:
                return True
        else:
            run_samples = 0
        previous_time = timestamp
    return False


def event_in_interval(
    signals: pd.DataFrame,
    signal: str,
    start_s: float,
    end_s: float,
    threshold: float,
    minimum_duration_seconds: int,
    interval_seconds: int,
) -> bool:
    """Detect one sustained event in the half-open interval [start_s, end_s)."""
    window = signals.loc[
        (signals["timestamp_s"] >= start_s) & (signals["timestamp_s"] < end_s),
        ["timestamp_s", signal],
    ]
    return _event_present(
        window["timestamp_s"].to_numpy(dtype=float),
        window[signal].to_numpy(dtype=float, na_value=np.nan),
        threshold=threshold,
        minimum_duration_seconds=minimum_duration_seconds,
        interval_seconds=interval_seconds,
    )