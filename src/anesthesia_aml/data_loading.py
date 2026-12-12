from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from anesthesia_aml.config import load_config


class VitalDBLoader:
    """Load configured VitalDB tracks and cache each case locally as Parquet."""

    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path)
        self.config = load_config(config_path)
        self.cache_dir = Path(self.config["paths"]["cache"])
        self.tracks: dict[str, str] = self.config["dataset"]["tracks"]
        if not {"MAP", "SpO2"}.issubset(self.tracks):
            raise ValueError("dataset.tracks must configure both MAP and SpO2")

    def _cache_path(self, case_id: int | str) -> Path:
        cache_key = json.dumps(
            {"case_id": str(case_id), "tracks": self.tracks},
            sort_keys=True,
        )
        digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"case-{digest}.parquet"

    def load_case(self, case_id: int | str) -> pd.DataFrame:
        """Return relative-time canonical signals for one case.

        Case IDs are used only to retrieve/cache source data; callers should not
        use them as model features or include them in public exports.
        """
        cache_path = self._cache_path(case_id)
        if cache_path.exists():
            return pd.read_parquet(cache_path)

        try:
            import vitaldb
        except ImportError as exc:
            raise RuntimeError(
                "Install the pinned dependencies to load VitalDB cases."
            ) from exc

        track_names = list(dict.fromkeys(self.tracks.values()))
        loaded = vitaldb.load_case(
            int(case_id),
            track_names,
            interval=float(self.config["dataset"]["resample_seconds"]),
        )
        if isinstance(loaded, pd.DataFrame):
            if len(loaded.columns) != len(track_names):
                raise ValueError("VitalDB returned an unexpected number of tracks")
            values = loaded.copy()
            values.columns = track_names
            index = values.index
            if isinstance(index, pd.RangeIndex):
                timestamps = (
                    index.to_numpy(dtype=float)
                    * float(self.config["dataset"]["resample_seconds"])
                )
            elif isinstance(index, pd.TimedeltaIndex):
                timestamps = index.total_seconds().to_numpy(dtype=float)
            else:
                timestamps = pd.to_numeric(
                    pd.Index(index), errors="raise"
                ).to_numpy(dtype=float)
        else:
            values = pd.DataFrame(loaded, columns=track_names)
            timestamps = (
                np.arange(len(values), dtype=float)
                * float(self.config["dataset"]["resample_seconds"])
            )  
           
        # VitalDB's loader returns uniformly sampled rows; make their relative
        # timestamps explicit so downstream windows cannot mistake row numbers
        # for seconds when the requested interval is greater than one second.
        values.insert(0, "timestamp_s", timestamps)
        rename = {track: canonical for canonical, track in self.tracks.items()}
        loaded = values.rename(columns=rename)
        loaded["timestamp_s"] = pd.to_numeric(loaded["timestamp_s"], errors="raise")

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        loaded.to_parquet(cache_path, index=False)
        return loaded


def signal_quality_report(
    signals: pd.DataFrame,
    case_id: int | str,
    signal_columns: tuple[str, ...] = ("MAP", "SpO2", "HR"),
) -> pd.DataFrame:
    """Summarize non-missing coverage per signal without exporting identifiers."""
    rows: list[dict[str, Any]] = []
    for column in signal_columns:
        if column not in signals:
            continue
        rows.append(
            {
                "case_id": str(case_id),
                "signal": column,
                "sample_count": int(len(signals)),
                "valid_count": int(signals[column].notna().sum()),
                "valid_fraction": float(signals[column].notna().mean())
                if len(signals)
                else 0.0,
            }
        )
    return pd.DataFrame(rows)