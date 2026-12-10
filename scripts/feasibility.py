"""Week-1 feasibility check for the anesthesia event-forecasting project.

Run from the project root:

    python scripts/feasibility.py --n-cases 5        # quick smoke test first
    python scripts/feasibility.py --n-cases 200      # the real pilot
    python scripts/feasibility.py --n-cases 200 --variants   # also test fallbacks

It answers one question: do both targets have enough positive windows?
Gate (from the specification): at least 100 positive windows from at least
30 distinct cases, for each target.
"""
from __future__ import annotations

import argparse
import copy
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from anesthesia_aml.config import load_config
from anesthesia_aml.data_loading import VitalDBLoader
from anesthesia_aml.preprocessing import clean_and_resample, coverage_fraction
from anesthesia_aml.windows import build_case_windows

CASES_URL = "https://api.vitaldb.net/cases"
GATE_MIN_POSITIVE_WINDOWS = 100
GATE_MIN_POSITIVE_CASES = 30
REQUIRED_CLINICAL_COLUMNS = ["caseid", "anestart", "aneend", "age"]


def load_clinical(config: dict, local_csv: str | None) -> pd.DataFrame:
    """Load the VitalDB clinical table (cached after the first download)."""
    cache = Path(config["paths"]["cache"]) / "clinical_cases.csv"
    source = local_csv or (cache if cache.exists() else CASES_URL)
    clinical = pd.read_csv(source)
    if source == CASES_URL:
        cache.parent.mkdir(parents=True, exist_ok=True)
        clinical.to_csv(cache, index=False)
    missing = [c for c in REQUIRED_CLINICAL_COLUMNS if c not in clinical.columns]
    if missing:
        raise ValueError(
            f"Clinical table lacks columns {missing}. Found: {list(clinical.columns)}"
        )
    return clinical.set_index("caseid", drop=False)


def candidate_case_ids(config: dict, case_ids_file: str | None) -> list[int]:
    """Cases that have both the MAP and SpO2 tracks."""
    if case_ids_file:
        return [int(x) for x in Path(case_ids_file).read_text().split()]
    import vitaldb

    tracks = config["dataset"]["tracks"]
    return sorted(int(c) for c in vitaldb.find_cases([tracks["MAP"], tracks["SpO2"]]))


def is_cardiac(row: pd.Series) -> bool:
    text = " ".join(str(row.get(col, "")) for col in ("optype", "department")).lower()
    return "cardi" in text


def label_definitions(base: dict, include_variants: bool) -> dict[str, dict]:
    """Main definition plus (optionally) the fallback ladder from the spec."""
    defs = {"main": copy.deepcopy(base)}
    if include_variants:
        def tweak(**changes):
            labels = copy.deepcopy(base)
            labels["desaturation"].update(changes)
            return labels

        defs["desat<90_10s"] = tweak(minimum_duration_seconds=10)
        defs["desat<92_30s"] = tweak(threshold=92)
        defs["desat<92_10s"] = tweak(threshold=92, minimum_duration_seconds=10)
        severe = copy.deepcopy(base)
        # Ladder step 4: severe hypotension placed in the second target's slot.
        severe["desaturation"] = {
            "signal": "MAP",
            "threshold": 55,
            "comparison": "less_than",
            "minimum_duration_seconds": 60,
        }
        defs["slot2=MAP<55_60s"] = severe
    return defs


def write_temp_configs(config: dict, definitions: dict[str, dict], folder: Path):
    paths = {}
    for name, labels in definitions.items():
        cfg = copy.deepcopy(config)
        cfg["labels"] = labels
        path = folder / f"config_{len(paths)}.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        paths[name] = path
    return paths


def effective_phase(
    signals: pd.DataFrame, anesthesia_start_s: float, anesthesia_end_s: float
) -> tuple[float, float] | None:
    """Clip anesthesia to the time both MAP and SpO2 actually have data.

    In VitalDB, anesthesia often starts before the recording (negative
    anestart) and sometimes ends after the signals stop.
    """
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


def static_features(row: pd.Series) -> dict:
    return {
        "age": row.get("age"),
        "sex": row.get("sex"),
        "bmi": row.get("bmi"),
        "asa_class": row.get("asa"),
        "emergency": row.get("emop"),
        "surgery_type": row.get("optype"),
        "anesthesia_type": row.get("ane_type"),
    }


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (definition, design), part in results.groupby(["definition", "design"]):
        row = {
            "definition": definition,
            "design": design,
            "cases_with_windows": int((part["n_windows"] > 0).sum()),
            "windows": int(part["n_windows"].sum()),
        }
        for target in ("hypotension", "desaturation"):
            positives = part[f"pos_{target}"]
            row[f"{target}_pos_windows"] = int(positives.sum())
            row[f"{target}_pos_cases"] = int((positives > 0).sum())
            row[f"{target}_prevalence_%"] = round(
                100 * positives.sum() / max(row["windows"], 1), 2
            )
            row[f"{target}_gate"] = bool(
                positives.sum() >= GATE_MIN_POSITIVE_WINDOWS
                and (positives > 0).sum() >= GATE_MIN_POSITIVE_CASES
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--n-cases", type=int, default=200)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--variants", action="store_true")
    parser.add_argument("--clinical-csv", default=None, help="local copy of the cases table")
    parser.add_argument("--case-ids-file", default=None, help="text file of case IDs to use")
    parser.add_argument("--out", default="reports/tables")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = args.seed if args.seed is not None else int(config["project"]["seed"])
    step = int(config["dataset"]["resample_seconds"])
    min_duration = float(config["dataset"]["minimum_case_duration_seconds"])
    min_coverage = float(config["dataset"]["minimum_case_signal_coverage"])
    adult_age = float(config["dataset"]["adult_age_years"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    clinical = load_clinical(config, args.clinical_csv)
    flow: Counter = Counter()
    ids = candidate_case_ids(config, args.case_ids_file)
    flow["1 have MAP and SpO2 tracks"] = len(ids)

    eligible = []
    for case_id in ids:
        if case_id not in clinical.index:
            flow["x missing from clinical table"] += 1
            continue
        row = clinical.loc[case_id]
        if not row["age"] >= adult_age:
            flow["x not adult"] += 1
        elif is_cardiac(row):
            flow["x cardiac surgery"] += 1
        elif not (row["aneend"] - row["anestart"]) >= min_duration:
            flow["x anesthesia too short"] += 1
        else:
            eligible.append(case_id)
    flow["2 pass clinical filters"] = len(eligible)

    rng = np.random.default_rng(seed)
    rng.shuffle(eligible)
    chosen = eligible[: args.n_cases]
    flow["3 sampled for pilot"] = len(chosen)

    definitions = label_definitions(config["labels"], args.variants)
    loader = VitalDBLoader(args.config)
    results = []

    with tempfile.TemporaryDirectory() as tmp:
        config_paths = write_temp_configs(config, definitions, Path(tmp))
        for i, case_id in enumerate(chosen, start=1):
            row = clinical.loc[case_id]
            start, end = float(row["anestart"]), float(row["aneend"])
            try:
                raw = loader.load_case(case_id)
                signals = clean_and_resample(
                    raw, config["signals"]["valid_ranges"], step
                )
                bounds = effective_phase(signals, start, end)
                if bounds is None:
                    flow["x no usable MAP/SpO2 overlap"] += 1
                    continue
                start, end = bounds
                if end - start < min_duration:
                    flow["x usable phase too short"] += 1
                    continue
                phase = signals[(signals["timestamp_s"] >= start) & (signals["timestamp_s"] < end)]
                expected = int((end - start) // step)
                coverage = min(
                    coverage_fraction(phase["MAP"], expected),
                    coverage_fraction(phase["SpO2"], expected),
                )
                if coverage < min_coverage:
                    flow["x low MAP/SpO2 coverage"] += 1
                    continue
                flow["4 passed signal coverage"] += 1

                subject = row.get("subjectid")
                patient_id = None if pd.isna(subject) else str(int(subject))
                produced = False
                for name, cfg_path in config_paths.items():
                    designs = ("A", "B") if name == "main" else ("B",)
                    for design in designs:
                        windows = build_case_windows(
                            signals, case_id, start, end, cfg_path, design,
                            static_features(row), patient_id,
                        )
                        n = len(windows)
                        produced = produced or n > 0
                        results.append({
                            "definition": name,
                            "design": design,
                            "case_id": str(case_id),
                            "n_windows": n,
                            "pos_hypotension": int(windows["hypotension"].sum()) if n else 0,
                            "pos_desaturation": int(windows["desaturation"].sum()) if n else 0,
                        })
                flow["5 produced at least one window"] += int(produced)
            except Exception as exc:  # keep going; record why
                flow[f"x error: {type(exc).__name__}"] += 1
                print(f"  case {case_id}: {type(exc).__name__}: {exc}")
            if i % 10 == 0 or i == len(chosen):
                print(f"processed {i}/{len(chosen)} cases")

    flow_table = pd.DataFrame(sorted(flow.items()), columns=["step", "cases"])
    flow_table.to_csv(out / "feasibility_flow.csv", index=False)
    print("\nCase flow\n", flow_table.to_string(index=False))

    if not results:
        print("\nNo windows were produced. Check the messages above.")
        return
    per_case = pd.DataFrame(results)
    per_case.to_csv(out / "feasibility_cases.csv", index=False)
    summary = summarize(per_case)
    summary.to_csv(out / "feasibility_summary.csv", index=False)
    print("\nSummary (gate: >=%d positive windows from >=%d cases)\n"
          % (GATE_MIN_POSITIVE_WINDOWS, GATE_MIN_POSITIVE_CASES))
    print(summary.T.to_string(header=False))

    main_b = summary[(summary["definition"] == "main") & (summary["design"] == "B")]
    if not main_b.empty:
        for target in ("hypotension", "desaturation"):
            passed = bool(main_b.iloc[0][f"{target}_gate"])
            print(f"\n{target}: {'PASS' if passed else 'FAIL'} on the main definition, Design B")
            if not passed and not args.variants:
                print("  -> rerun with --variants to test the fallback ladder")


if __name__ == "__main__":
    main()