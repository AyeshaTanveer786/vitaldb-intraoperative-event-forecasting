import pandas as pd
import pytest

from anesthesia_aml.splits import assert_group_disjoint, make_group_splits


def test_group_splits_keep_cases_disjoint():
    frame = pd.DataFrame(
        {
            "case_id": [f"case-{case}" for case in range(20) for _ in range(3)],
            "feature": range(60),
        }
    )
    splits = make_group_splits(frame, seed=3)
    assert_group_disjoint(frame, splits)
    assert sum(len(indices) for indices in splits.values()) == len(frame)


def test_group_overlap_is_rejected():
    frame = pd.DataFrame({"case_id": ["a", "b", "c"]})
    with pytest.raises(AssertionError):
        assert_group_disjoint(
            frame,
            {"train": [0, 1], "validation": [1], "test": [2]},
        )