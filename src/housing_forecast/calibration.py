"""Conformal calibration of forecast intervals.

The model's q10-q90 interval covered only ~54% of realized prices, far below the nominal 80%.
Split-conformal (CQR) adjustment fixes this empirically: on the validation window - never used
for fitting weights - measure how far actual prices fall outside the raw interval (in log space,
so states of very different price levels are comparable) and widen (or narrow) the interval by
the conformal quantile of those distances, per forecast horizon.

The guarantee assumes calibration and future errors are exchangeable; time series only
approximately satisfy this, so realized coverage is still tracked by `housing-forecast accuracy`.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class Calibration:
    coverage: float
    state_adjust: list[float]  # log-space widening per horizon (index 0 = 1 month ahead)
    national_adjust: list[float]
    state_n: list[int]
    national_n: int
    window: dict[str, str] = field(default_factory=dict)
    validation: dict[str, float] = field(default_factory=dict)  # coverage on the calibration window
    test: dict[str, Any] = field(default_factory=dict)  # coverage on the untouched test window

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dataclasses.asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> Calibration | None:
        path = Path(path)
        return cls(**json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else None

    def adjust(self, horizon: int, national: bool = False) -> float:
        values = self.national_adjust if national else self.state_adjust
        return values[min(max(horizon, 1), len(values)) - 1]


def conformity_scores(frame: pd.DataFrame) -> pd.Series:
    """How far each actual lies outside its interval, in log units (negative = inside)."""
    log_actual = np.log(frame["actual"])
    return np.maximum(np.log(frame["lower"]) - log_actual, log_actual - np.log(frame["upper"]))


def conformal_quantile(scores: np.ndarray, coverage: float) -> float:
    """Finite-sample split-conformal quantile: the ceil((n+1)*coverage)-th smallest score."""
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    if n == 0:
        return 0.0
    rank = math.ceil((n + 1) * coverage)
    return float(scores[min(rank, n) - 1])


def fit_calibration(
    state_windows: pd.DataFrame, national_windows: pd.DataFrame, coverage: float, horizon: int
) -> Calibration:
    """``*_windows`` need columns horizon, actual, lower, upper (raw model interval)."""
    state = state_windows.assign(score=conformity_scores(state_windows))
    adjust, counts = [], []
    for h in range(1, horizon + 1):
        scores = state.loc[state["horizon"] == h, "score"].to_numpy()
        adjust.append(conformal_quantile(scores, coverage) if len(scores) else (adjust[-1] if adjust else 0.0))
        counts.append(len(scores))
    # Only ever widen: the observed failure was intervals that were too narrow, and narrowing based on a
    # short validation window is fragile (on real data a narrowed national interval covered 49% out of
    # sample). Uncertainty also should not shrink with horizon.
    adjust = np.maximum.accumulate(np.maximum(adjust, 0.0)).tolist()

    # Only one national series, so horizons are pooled into a single adjustment.
    national_scores = conformity_scores(national_windows).to_numpy() if len(national_windows) else np.array([])
    national = max(conformal_quantile(national_scores, coverage), 0.0)
    calibration = Calibration(
        coverage=coverage,
        state_adjust=[round(a, 6) for a in adjust],
        national_adjust=[round(national, 6)] * horizon,
        state_n=counts,
        national_n=len(national_scores),
    )
    calibration.validation = {
        "state_raw": interval_coverage(state_windows),
        "state_calibrated": interval_coverage(apply_calibration(state_windows, calibration)),
        "national_raw": interval_coverage(national_windows),
        "national_calibrated": interval_coverage(apply_calibration(national_windows, calibration, national=True)),
    }
    return calibration


def apply_calibration(frame: pd.DataFrame, calibration: Calibration | None, national: bool = False) -> pd.DataFrame:
    """Widen ``lower``/``upper`` by the horizon's adjustment; keeps the median inside the interval."""
    if calibration is None or frame.empty:
        return frame
    out = frame.copy()
    factor = np.exp(out["horizon"].map(lambda h: calibration.adjust(int(h), national)).astype(float))
    out["lower"] = np.minimum(out["lower"] / factor, out["median"])
    out["upper"] = np.maximum(out["upper"] * factor, out["median"])
    return out


def interval_coverage(frame: pd.DataFrame) -> float | None:
    if frame.empty:
        return None
    inside = (frame["actual"] >= frame["lower"]) & (frame["actual"] <= frame["upper"])
    return round(float(inside.mean()), 4)
