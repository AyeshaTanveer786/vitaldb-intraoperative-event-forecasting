from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from anesthesia_aml.config import load_config
from anesthesia_aml.preprocessing import coverage_fraction, event_in_interval


METADATA_COLUMNS = {
    "case_id",
    "patient_id",
    "prediction_time_s",
    "input_start_s",
    "outcome_end_s",
    "hypotension",
    "desaturation",
}


def _signal_features(
    window: pd.DataFrame,
    signal: str,
    reference_threshold: float,
    expected_samples: int,
) -> dict[str, float]:
    values = window[signal].to_numpy(dtype=float, na_value=np.nan)
    times = window["timestamp_s"].to_numpy(dtype=float)
    valid = np.isfinite(values)
    observed = values[valid]
    features = {
        f"{signal}_coverage": coverage_fraction(window[signal], expected_samples),
        f"{signal}_missing": float(not valid.all()),
    }
    if observed.size == 0:
        return {
            **features,
            **{
                f"{signal}_{name}": float("nan")
                for name in ("mean", "min", "max", "std", "slope", "last", "below")
            },
        }

    features.update(
        {
            f"{signal}_mean": float(np.mean(observed)),
            f"{signal}_min": float(np.min(observed)),
            f"{signal}_max": float(np.max(observed)),
            f"{signal}_std": float(np.std(observed)),
            f"{signal}_slope": float(
                np.polyfit(times[valid] - times[valid][0], observed, 1)[0]
                if observed.size > 1
                else 0.0
            ),
            f"{signal}_last": float(observed[-1]),
            f"{signal}_below": float(np.mean(observed < reference_threshold)),
        }
    )
    return features


def _is_ongoing(
    signals: pd.DataFrame,
    label_config: dict[str, Any],
    prediction_time_s: float,
    lookback_seconds: int,
    interval_seconds: int,
) -> bool:
    return event_in_interval(
        signals,
        signal=label_config["signal"],
        start_s=prediction_time_s - lookback_seconds,
        end_s=prediction_time_s,
        threshold=float(label_config["threshold"]),
        minimum_duration_seconds=int(label_config["minimum_duration_seconds"]),
        interval_seconds=interval_seconds,
    )


def build_case_windows(
    signals: pd.DataFrame,
    case_id: str | int,
    anesthesia_start_s: float,
    anesthesia_end_s: float,
    config_path: str | Path,
    design: str = "A",
    static_features: dict[str, Any] | None = None,
    patient_id: str | None = None,
) -> pd.DataFrame:
    """Build paired-label windows; features use only timestamps before prediction."""
    if design not in {"A", "B"}:
        raise ValueError("design must be 'A' or 'B'")
    required = {"timestamp_s", "MAP", "SpO2"}
    if required - set(signals.columns):
        raise ValueError(f"signals must include {sorted(required)}")
    if not signals["timestamp_s"].is_monotonic_increasing:
        raise ValueError("signals must be sorted by timestamp_s")

    config = load_config(config_path)
    window_cfg = config["windows"]
    label_cfg = config["labels"]
    step = int(config["dataset"]["resample_seconds"])
    input_seconds = int(window_cfg["input_seconds"])
    outcome_seconds = int(window_cfg["outcome_seconds"])
    stride = int(window_cfg["stride_seconds"])
    expected_input = input_seconds // step
    expected_outcome = outcome_seconds // step
    if input_seconds % step or outcome_seconds % step:
        raise ValueError("window lengths must be divisible by the resampling interval")

    phase_start = (
        anesthesia_start_s
        + float(window_cfg["eligible_phase_start_offset_seconds"])
    )
    phase_end = (
        anesthesia_end_s
        - float(window_cfg["eligible_phase_end_offset_seconds"])
    )
    first_prediction = phase_start + input_seconds
    last_prediction = phase_end - outcome_seconds
    if last_prediction < first_prediction:
        return pd.DataFrame()

    thresholds = config["signals"]["feature_reference_thresholds"]
    allowed_static = set(config["features"]["static_allowlist"])
    static = {
        key: value
        for key, value in (static_features or {}).items()
        if key in allowed_static
    }
    records: list[dict[str, Any]] = []

    for prediction_time in np.arange(
        first_prediction, last_prediction + 1e-9, stride, dtype=float
    ):
        input_start = prediction_time - input_seconds
        outcome_end = prediction_time + outcome_seconds
        input_window = signals.loc[
            (signals["timestamp_s"] >= input_start)
            & (signals["timestamp_s"] < prediction_time)
        ]
        outcome_window = signals.loc[
            (signals["timestamp_s"] >= prediction_time)
            & (signals["timestamp_s"] < outcome_end)
        ]
        coverage_signals = ("MAP", "SpO2")
        coverage = [
            coverage_fraction(window[signal], expected)
            for window, expected in (
                (input_window, expected_input),
                (outcome_window, expected_outcome),
            )
            for signal in coverage_signals
        ]
        if min(coverage) < float(window_cfg["minimum_window_coverage"]):
            continue

        labels = {
            target: int(
                event_in_interval(
                    signals,
                    signal=spec["signal"],
                    start_s=prediction_time,
                    end_s=outcome_end,
                    threshold=float(spec["threshold"]),
                    minimum_duration_seconds=int(spec["minimum_duration_seconds"]),
                    interval_seconds=step,
                )
            )
            for target, spec in label_cfg.items()
        }
        if design == "B" and any(
            _is_ongoing(
                signals,
                spec,
                prediction_time,
                int(window_cfg["new_onset_lookback_seconds"]),
                step,
            )
            for spec in label_cfg.values()
        ):
            continue

        record: dict[str, Any] = {
            "case_id": str(case_id),
            "patient_id": patient_id,
            "input_start_s": float(input_start),
            "prediction_time_s": float(prediction_time),
            "outcome_end_s": float(outcome_end),
            "hypotension": labels["hypotension"],
            "desaturation": labels["desaturation"],
        }
        for signal in ("MAP", "SpO2", "HR"):
            if signal not in input_window:
                continue
            record.update(
                _signal_features(
                    input_window,
                    signal,
                    float(thresholds.get(signal, 0)),
                    expected_input,
                )
            )
        record.update({f"static_{key}": value for key, value in static.items()})
        records.append(record)

    return pd.DataFrame.from_records(records)


def feature_columns(windows: pd.DataFrame) -> list[str]:
    """Return model columns while excluding case IDs, times, and target labels."""
    return [column for column in windows.columns if column not in METADATA_COLUMNS]