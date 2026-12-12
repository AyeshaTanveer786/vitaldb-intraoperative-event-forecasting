"""Alert-episode metrics: count alarms the way a clinician experiences them.

Window-level metrics count every minute separately, so one false alarm that
lasts ten minutes looks like ten false alarms. Here an alarm fires at most once
per refractory period within a case.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def alarm_episode_metrics(
    frame: pd.DataFrame,
    y_col: str,
    score_col: str,
    threshold: float,
    *,
    time_col: str = "prediction_time_s",
    case_col: str = "case_id",
    stride_seconds: int = 60,
    refractory_seconds: int = 300,
) -> dict[str, float]:
    """Return alarm-level metrics.

    An alarm fires when score >= threshold and no alarm fired in the previous
    `refractory_seconds` of the same case. An alarm is true if its window's
    label is 1. An event is a run of consecutive positive windows; it is
    caught if an alarm fired inside the run.
    """
    n_alarms = n_true = n_events = n_caught = n_windows = 0
    cases = 0
    for _, group in frame.groupby(case_col, sort=False):
        group = group.sort_values(time_col)
        times = group[time_col].to_numpy(dtype=float)
        labels = group[y_col].to_numpy(dtype=int)
        fires = group[score_col].to_numpy(dtype=float) >= threshold
        cases += 1
        n_windows += len(group)

        alarm_idx: list[int] = []
        last_alarm = -np.inf
        for i in range(len(times)):
            if fires[i] and times[i] - last_alarm >= refractory_seconds:
                alarm_idx.append(i)
                last_alarm = times[i]
        alarm_arr = np.asarray(alarm_idx, dtype=int)
        n_alarms += alarm_arr.size
        n_true += int(labels[alarm_arr].sum()) if alarm_arr.size else 0

        positive = np.flatnonzero(labels == 1)
        if positive.size:
            gaps = np.diff(times[positive]) > stride_seconds + 1e-6
            run_id = np.cumsum(np.r_[True, gaps])
            n_events += int(run_id.max())
            caught_mask = np.isin(positive, alarm_arr)
            n_caught += len(set(run_id[caught_mask].tolist()))

    hours = n_windows * stride_seconds / 3600.0
    n_false = n_alarms - n_true
    return {
        "alarms": float(n_alarms),
        "false_alarms": float(n_false),
        "false_alarms_per_hour": n_false / max(hours, 1e-9),
        "false_alarms_per_case": n_false / max(cases, 1),
        "alarm_precision": n_true / max(n_alarms, 1),
        "events": float(n_events),
        "event_recall": n_caught / max(n_events, 1),
    }