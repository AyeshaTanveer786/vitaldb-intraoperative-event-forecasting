from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def make_group_splits(
    frame: pd.DataFrame,
    group_column: str = "case_id",
    seed: int = 42,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> dict[str, np.ndarray]:
    """Split rows by case/patient group so no group's windows cross partitions."""
    fractions = (train_fraction, validation_fraction, test_fraction)
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("train/validation/test fractions must sum to 1")
    if group_column not in frame:
        raise ValueError(f"Missing grouping column: {group_column}")
    groups = frame[group_column].astype(str).to_numpy()
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError("At least three distinct groups are required")

    first_split = GroupShuffleSplit(
        n_splits=1,
        train_size=train_fraction,
        random_state=seed,
    )
    train_idx, remainder_idx = next(
        first_split.split(frame, groups=groups)
    )
    remainder = frame.iloc[remainder_idx]
    remainder_groups = groups[remainder_idx]
    test_share_of_remainder = test_fraction / (
        validation_fraction + test_fraction
    )
    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=test_share_of_remainder,
        random_state=seed + 1,
    )
    val_local, test_local = next(
        second_split.split(remainder, groups=remainder_groups)
    )
    return {
        "train": np.sort(train_idx),
        "validation": np.sort(remainder_idx[val_local]),
        "test": np.sort(remainder_idx[test_local]),
    }


def assert_group_disjoint(
    frame: pd.DataFrame,
    splits: dict[str, np.ndarray],
    group_column: str = "case_id",
) -> None:
    group_sets = {
        name: set(frame.iloc[index][group_column].astype(str))
        for name, index in splits.items()
    }
    names = list(group_sets)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            overlap = group_sets[left] & group_sets[right]
            if overlap:
                raise AssertionError(
                    f"Groups overlap between {left} and {right}: {sorted(overlap)}"
                )