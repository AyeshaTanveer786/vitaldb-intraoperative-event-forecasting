"""Compare VitalDB clinical times with the real signal timestamps.

Run from the project root (after feasibility.py has downloaded the clinical table):

    python scripts/inspect_cases.py --n 8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from anesthesia_aml.config import load_config
from anesthesia_aml.data_loading import VitalDBLoader


def first_last_valid(raw: pd.DataFrame, signal: str) -> tuple[float, float]:
    valid = raw.loc[raw[signal].notna(), "timestamp_s"]
    if valid.empty:
        return float("nan"), float("nan")
    return float(valid.iloc[0]), float(valid.iloc[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    config = load_config(args.config)
    clinical = pd.read_csv(Path(config["paths"]["cache"]) / "clinical_cases.csv")
    clinical = clinical.set_index("caseid", drop=False)

    import vitaldb

    tracks = config["dataset"]["tracks"]
    ids = sorted(int(c) for c in vitaldb.find_cases([tracks["MAP"], tracks["SpO2"]]))
    ids = [c for c in ids if c in clinical.index]
    rng = np.random.default_rng(args.seed)
    sample = rng.choice(ids, size=min(args.n, len(ids)), replace=False)

    loader = VitalDBLoader(args.config)
    rows = []
    for case_id in sample:
        row = clinical.loc[case_id]
        raw = loader.load_case(int(case_id))
        map_first, map_last = first_last_valid(raw, "MAP")
        spo2_first, spo2_last = first_last_valid(raw, "SpO2")
        rows.append({
            "caseid": int(case_id),
            "casestart": row.get("casestart"),
            "anestart": row.get("anestart"),
            "aneend": row.get("aneend"),
            "caseend": row.get("caseend"),
            "rec_end_s": float(raw["timestamp_s"].max()),
            "MAP_first": map_first,
            "MAP_last": map_last,
            "SpO2_first": spo2_first,
            "SpO2_last": spo2_last,
        })
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(table.round(0).to_string(index=False))
    table.to_csv(Path(config["paths"]["cache"]) / "inspect_cases.csv", index=False)


if __name__ == "__main__":
    main()