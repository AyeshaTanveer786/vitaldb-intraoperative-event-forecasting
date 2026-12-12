from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from anesthesia_aml.alarms import alarm_episode_metrics


def make_case(case_id, n=100, event=None, high=()):
    """Windows every 60 s; `event` is a (start, end) index range with label 1."""
    y = np.zeros(n, dtype=int)
    if event:
        y[event[0]:event[1]] = 1
    score = np.zeros(n)
    for i in high:
        score[i] = 1.0
    return pd.DataFrame({
        "case_id": case_id,
        "prediction_time_s": np.arange(n) * 60.0,
        "y": y,
        "score": score,
    })


def run(frame, **kw):
    return alarm_episode_metrics(frame, "y", "score", 0.5, **kw)


def test_one_true_alarm_and_one_false_alarm():
    case = make_case("a", event=(40, 50), high=[42, 43, 44, 80, 81])
    m = run(case)
    assert m["alarms"] == 2          # 42 (true) and 80 (false); 43/44/81 suppressed
    assert m["false_alarms"] == 1
    assert m["events"] == 1
    assert m["event_recall"] == 1.0
    assert m["alarm_precision"] == pytest.approx(0.5)


def test_consecutive_high_scores_count_as_one_alarm_not_many():
    case = make_case("a", high=list(range(10, 14)))   # 4 minutes, no event
    m = run(case)
    assert m["alarms"] == 1
    assert m["false_alarms"] == 1


def test_missed_event_lowers_recall():
    case = make_case("a", event=(40, 50), high=[])
    m = run(case)
    assert m["alarms"] == 0
    assert m["event_recall"] == 0.0


def test_two_separate_events_are_counted_separately():
    case = make_case("a", event=(20, 25), high=[21])
    other = make_case("a", event=(60, 65), high=[])
    case.loc[60:64, "y"] = 1
    m = run(case)
    assert m["events"] == 2
    assert m["event_recall"] == pytest.approx(0.5)


def test_refractory_is_per_case():
    a = make_case("a", high=[10])
    b = make_case("b", high=[10])
    m = run(pd.concat([a, b], ignore_index=True))
    assert m["alarms"] == 2


def test_alarm_can_fire_again_after_the_refractory_period():
    case = make_case("a", high=[10, 20])  # 10 minutes apart > 5 minutes
    assert run(case)["alarms"] == 2


def test_rates_use_monitored_hours():
    case = make_case("a", n=120, high=[10])   # 120 windows x 60 s = 2 hours
    m = run(case)
    assert m["false_alarms_per_hour"] == pytest.approx(0.5)
    assert m["false_alarms_per_case"] == pytest.approx(1.0)