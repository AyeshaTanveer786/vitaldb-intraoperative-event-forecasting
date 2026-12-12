"""Build full modeling datasets (Design A & B) and grouped train/val/test splits."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from anesthesia_aml.config import load_config
from anesthesia_aml.data_loading import VitalDBLoader
from anesthesia_aml.preprocessing import clean_and_resample, coverage_fraction
from anesthesia_aml.splits import assert_group_disjoint, make_group_splits
from anesthesia_aml.windows import build_case_windows

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
CASES_URL = "https://api.vitaldb.net/cases"


def load_clinical(config: dict[str, Any]) -> pd.DataFrame:
    """Load the VitalDB clinical table (reusing cached clinical_cases.csv)."""
    cache = Path(config["paths"]["cache"]) / "clinical_cases.csv"
    if cache.exists():
        clinical = pd.read_csv(cache)
    else:
        clinical = pd.read_csv(CASES_URL)
        cache.parent.mkdir(parents=True, exist_ok=True)
        clinical.to_csv(cache, index=False)
    return clinical.set_index("caseid", drop=False)


def candidate_case_ids(config: dict[str, Any]) -> list[int]:
    """Return sorted case IDs that have both MAP and SpO2 tracks (cached locally)."""
    cache_file = Path(config["paths"]["cache"]) / "candidate_case_ids.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached:
            return sorted(int(c) for c in cached)

    import vitaldb

    tracks = config["dataset"]["tracks"]
    ids = sorted(int(c) for c in vitaldb.find_cases([tracks["MAP"], tracks["SpO2"]]))
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(ids), encoding="utf-8")
    return ids


def is_cardiac(row: pd.Series) -> bool:
    text = " ".join(str(row.get(col, "")) for col in ("optype", "department")).lower()
    return "cardi" in text


def effective_phase(
    signals: pd.DataFrame, anesthesia_start_s: float, anesthesia_end_s: float
) -> tuple[float, float] | None:
    """Clip anesthesia to the interval where both MAP and SpO2 have valid data."""
    first_valid, last_valid = [], []
    for signal in ("MAP", "SpO2"):
        valid = signals.loc[signals[signal].notna(), "timestamp_s"]
        if valid.empty:
            return None
        first_valid.append(float(valid.iloc[0]))
        last_valid.append(float(valid.iloc[-1]))
    start = max(anesthesia_start_s, *first_valid)
    end = min(anesthesia_end_s, *last_valid)
    return (start, end) if end > start else None


def static_features(row: pd.Series) -> dict[str, Any]:
    return {
        "age": row.get("age"),
        "sex": row.get("sex"),
        "bmi": row.get("bmi"),
        "asa_class": row.get("asa"),
        "emergency": row.get("emop"),
        "surgery_type": row.get("optype"),
        "anesthesia_type": row.get("ane_type"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Anesthesia AML modeling tables.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Optional cap on eligible cases to process (default: all eligible cases).",
    )
    parser.add_argument(
        "--cached-only",
        action="store_true",
        help="Process only cases already downloaded in data/cache (zero network downloads).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    step = int(config["dataset"]["resample_seconds"])
    min_duration = float(config["dataset"]["minimum_case_duration_seconds"])
    min_coverage = float(config["dataset"]["minimum_case_signal_coverage"])
    adult_age = float(config["dataset"]["adult_age_years"])

    clinical = load_clinical(config)
    ids = candidate_case_ids(config)

    eligible: list[int] = []
    for case_id in ids:
        if case_id not in clinical.index:
            continue
        row = clinical.loc[case_id]
        if not (row["age"] >= adult_age):
            continue
        if is_cardiac(row):
            continue
        if not ((row["aneend"] - row["anestart"]) >= min_duration):
            continue
        eligible.append(case_id)

    loader = VitalDBLoader(args.config)
    if args.cached_only:
        eligible = [cid for cid in eligible if loader._cache_path(cid).exists()]

    if args.max_cases is not None:
        eligible = eligible[: args.max_cases]

    total = len(eligible)
    print(f"Eligible cases to process: {total}")

    flow: Counter[str] = Counter()
    frames_a: list[pd.DataFrame] = []
    frames_b: list[pd.DataFrame] = []

    for idx, case_id in enumerate(eligible, start=1):
        row = clinical.loc[case_id]
        start, end = float(row["anestart"]), float(row["aneend"])
        try:
            raw = loader.load_case(case_id)
            signals = clean_and_resample(raw, config["signals"]["valid_ranges"], step)
            bounds = effective_phase(signals, start, end)
            if bounds is None:
                flow["x no usable MAP/SpO2 overlap"] += 1
                continue
            start, end = bounds
            if (end - start) < min_duration:
                flow["x usable phase too short"] += 1
                continue

            phase = signals[
                (signals["timestamp_s"] >= start) & (signals["timestamp_s"] < end)
            ]
            expected = int((end - start) // step)
            coverage = min(
                coverage_fraction(phase["MAP"], expected),
                coverage_fraction(phase["SpO2"], expected),
            )
            if coverage < min_coverage:
                flow["x low MAP/SpO2 coverage"] += 1
                continue

            subject = row.get("subjectid")
            patient_id = None if pd.isna(subject) else str(int(subject))
            static = static_features(row)

            win_a = build_case_windows(
                signals, case_id, start, end, args.config, "A", static, patient_id
            )
            win_b = build_case_windows(
                signals, case_id, start, end, args.config, "B", static, patient_id
            )
            if win_b.empty:
                flow["x no windows produced"] += 1
                continue

            frames_a.append(win_a)
            frames_b.append(win_b)
            flow["usable cases"] += 1
        except Exception as exc:
            flow[f"x error: {type(exc).__name__}"] += 1

        if idx % 50 == 0 or idx == total:
            print(f"Processed {idx}/{total} cases (usable: {len(frames_b)})")

    if not frames_b:
        raise RuntimeError("No usable windows generated across all cases.")

    df_a = pd.concat(frames_a, ignore_index=True)
    df_b = pd.concat(frames_b, ignore_index=True)

    # Group by patient_id when present, falling back to case_id
    df_b["split_group"] = df_b["patient_id"].fillna(df_b["case_id"]).astype(str)
    split_cfg = config["splits"]
    splits_b = make_group_splits(
        df_b,
        group_column="split_group",
        seed=int(config["project"]["seed"]),
        train_fraction=float(split_cfg["train_fraction"]),
        validation_fraction=float(split_cfg["validation_fraction"]),
        test_fraction=float(split_cfg["test_fraction"]),
    )
    assert_group_disjoint(df_b, splits_b, group_column="split_group")

    split_map: dict[str, str] = {}
    for split_name, indices in splits_b.items():
        for cid in df_b.iloc[indices]["case_id"].unique():
            split_map[str(cid)] = split_name

    df_b = df_b.drop(columns=["split_group"])
    df_b["split"] = df_b["case_id"].map(split_map)
    df_a["split"] = df_a["case_id"].map(split_map)

    processed_dir = Path(config["paths"]["processed"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    df_a.to_parquet(processed_dir / "windows_design_a.parquet", index=False)
    df_b.to_parquet(processed_dir / "windows_design_b.parquet", index=False)

    splits_dir = Path("splits")
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "validation", "test"):
        case_ids = sorted(df_b.loc[df_b["split"] == split_name, "case_id"].unique())
        (splits_dir / f"{split_name}_cases.txt").write_text(
            "\n".join(case_ids) + "\n", encoding="utf-8"
        )

    summary_rows = []
    for design_name, frame in (("A", df_a), ("B", df_b)):
        for split_name in ("train", "validation", "test"):
            sub = frame[frame["split"] == split_name]
            summary_rows.append(
                {
                    "design": design_name,
                    "split": split_name,
                    "cases": sub["case_id"].nunique(),
                    "windows": len(sub),
                    "hypo_pos_windows": int(sub["hypotension"].sum()),
                    "hypo_pos_cases": int(
                        sub.loc[sub["hypotension"] == 1, "case_id"].nunique()
                    ),
                    "hypo_rate_%": round(100.0 * sub["hypotension"].mean(), 3),
                    "desat_pos_windows": int(sub["desaturation"].sum()),
                    "desat_pos_cases": int(
                        sub.loc[sub["desaturation"] == 1, "case_id"].nunique()
                    ),
                    "desat_rate_%": round(100.0 * sub["desaturation"].mean(), 3),
                }
            )
    summary_df = pd.DataFrame(summary_rows)
    tables_dir = Path("reports/tables")
    tables_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(tables_dir / "dataset_summary.csv", index=False)

    print("\nCase flow:", dict(flow))
    print("\nDataset Split Summary:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()